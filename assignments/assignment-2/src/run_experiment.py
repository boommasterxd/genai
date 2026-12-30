"""Compare the retrieved passages for all three paper pairs."""

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from string import Template
from subprocess import run
from tempfile import mkdtemp
from types import ModuleType


from variants import ASSIGNMENT_DIR, CHUNK_SIZE, INPUT_DIRS, MODEL, OVERLAP, TOP_K


PROMPT_PATH = ASSIGNMENT_DIR / "prompts/compare.txt"
ASSIGNMENT_1_SCRIPT = ASSIGNMENT_DIR.parent / "assignment-1/src/run_experiment.py"


# Reuse the Gemini settings, response checks and gold labels from Assignment 1.
def load_experiment() -> ModuleType:
    spec = spec_from_file_location("assignment_1", ASSIGNMENT_1_SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {ASSIGNMENT_1_SCRIPT}.")
    experiment = module_from_spec(spec)
    spec.loader.exec_module(experiment)
    return experiment


# Give each passage a unique label even if two passages come from the same page.
def format_paper(paper: dict, letter: str) -> tuple[str, set[str]]:
    excerpts = paper["excerpts"]
    if not isinstance(excerpts, list) or not excerpts:
        raise ValueError(f"Missing passages for Paper {letter}.")
    passages = []
    labels = set()
    for number, excerpt in enumerate(excerpts, 1):
        location = excerpt["location"].strip()
        text = excerpt["text"].strip()
        if not location or not text:
            raise ValueError(f"Missing location or text for passage {letter}{number}.")
        label = f"[Paper {letter}, {location}, {letter}{number}]"
        labels.add(label)
        passages.append(f"{label}\n{text}")
    return "\n\n".join(passages), labels


# Build one prompt per pair from the saved passages.
def load_runs(variant: str = "baseline") -> tuple[list[tuple[Path, str]], dict[str, set[str]]]:
    template = Template(PROMPT_PATH.read_text(encoding="utf-8"))
    if template.get_identifiers() != ["paper_a", "paper_b"]:
        raise ValueError("The prompt must include Paper A and Paper B in order.")
    files = sorted(INPUT_DIRS[variant].glob("*.json"))
    if len(files) != 3:
        raise ValueError("The input folder must contain three paper pairs.")
    runs = []
    sources = {}
    for path in files:
        pair = json.loads(path.read_text(encoding="utf-8"))
        if pair["pair_id"] != path.stem:
            raise ValueError(f"The pair ID does not match the filename in {path}.")
        for key in ("paper_a", "paper_b"):
            excerpts = pair[key]["excerpts"]
            primary = sum(item["score"] is not None for item in excerpts)
            maximum = 15 if variant == "expanded" else TOP_K[variant]
            if primary != TOP_K[variant] or len(excerpts) > maximum:
                raise ValueError(f"Unexpected passage count for {variant} in {path}.")
        paper_a, labels_a = format_paper(pair["paper_a"], "A")
        paper_b, labels_b = format_paper(pair["paper_b"], "B")
        prompt = template.substitute(paper_a=paper_a, paper_b=paper_b)
        result_path = Path(path.stem) / "compare-model-response.json"
        runs.append((result_path, prompt))
        sources[path.stem] = labels_a | labels_b
    return runs, sources


# Count each source separately, including labels grouped in one pair of brackets.
def citation_labels(explanation: str) -> list[str]:
    groups = re.findall(r"\[([^\[\]]*)\]", explanation)
    return [f"[{label.strip()}]" for group in groups for label in group.split(";")]


# Check the labels only. The evidence for each claim still needs a manual check.
def check_citations(run_dir: Path, sources: dict[str, set[str]]) -> int:
    valid_count = 0
    for pair_id, labels in sources.items():
        path = run_dir / pair_id / "compare-model-response.json"
        if not path.is_file():
            continue
        answer = json.loads(path.read_text(encoding="utf-8"))
        cited_labels = set(citation_labels(answer["explanation"]))
        unknown = cited_labels - labels
        known = cited_labels & labels
        missing = [
            letter for letter in ("A", "B")
            if not any(label.startswith(f"[Paper {letter},") for label in known)
        ]
        if unknown:
            print(f"{pair_id}: {len(unknown)} unknown citation labels.", file=sys.stderr)
        if missing:
            print(f"{pair_id}: Missing citations for Paper {', '.join(missing)}.", file=sys.stderr)
        if not unknown and not missing:
            valid_count += 1
    return valid_count


# Record the files and settings used for this run.
def save_metadata(run_dir: Path, variant: str, model: str, runs: list[tuple[Path, str]]) -> None:
    inputs = {}
    for path, prompt in runs:
        pair_id = path.parent.name
        data = (INPUT_DIRS[variant] / f"{pair_id}.json").read_bytes()
        pair = json.loads(data)
        inputs[pair_id] = {
            "input_sha256": sha256(data).hexdigest(),
            "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest(),
            "passages": {key: len(pair[key]["excerpts"]) for key in ("paper_a", "paper_b")},
        }
    try:
        commit = run(
            ["git", "rev-parse", "HEAD"], cwd=ASSIGNMENT_DIR, capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        commit = None
    metadata = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "git_head": commit or None,
        "variant": variant,
        "model": model,
        "embedding_model": MODEL,
        "chunk_size": CHUNK_SIZE,
        "overlap": OVERLAP,
        "top_k": TOP_K[variant],
        "template_sha256": sha256(PROMPT_PATH.read_bytes()).hexdigest(),
        "inputs": inputs,
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


# Check the inputs locally and send the prompts only when requested.
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=INPUT_DIRS, default="baseline")
    parser.add_argument(
        "--send", action="store_true",
        help="Send three requests to Gemini. By default, only check the inputs.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ASSIGNMENT_DIR / "results",
        help="Where to save runs (default: Assignment 2 results/).",
    )
    parser.add_argument(
        "--workers", type=int, choices=(1, 2), default=2,
        help="Number of requests to send at once (default: 2).",
    )
    args = parser.parse_args()
    try:
        experiment = load_experiment()
        runs, sources = load_runs(args.variant)
        gold_labels = experiment.load_gold_labels(set(sources))
        print(f"Model: {experiment.MODEL}\nVariant: {args.variant}")
        for pair_id, labels in sources.items():
            print(f"{pair_id}: {len(labels)} passages")
        if not args.send:
            print(f"Prepared {len(runs)} prompts. No requests sent.")
            return 0

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            parser.error("Set the GEMINI_API_KEY environment variable first.")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        run_dir = Path(mkdtemp(prefix=f"run-{args.variant}-", dir=args.output_dir))
        save_metadata(run_dir, args.variant, experiment.MODEL, runs)
        print(f"Results: {run_dir}\nParallel requests: {args.workers}\n", flush=True)
        valid_count, match_count = experiment.run_requests(
            api_key, runs, run_dir, args.workers, gold_labels
        )
        cited_count = check_citations(run_dir, sources)
    except (OSError, ImportError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Saved {valid_count}/{len(runs)} valid JSON answers.")
    print(f"Conflict type matches: {match_count}/{valid_count}.")
    print(f"Answers with known labels from both papers: {cited_count}/{valid_count}.")
    return 0 if cited_count == len(runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
