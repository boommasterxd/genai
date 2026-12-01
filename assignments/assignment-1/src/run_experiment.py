"""Run both prompts on all three paper pairs."""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPException
from pathlib import Path
from string import Template
from tempfile import mkdtemp
from typing import Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ASSIGNMENT_DIR = Path(__file__).resolve().parents[1]
PROMPT_DIR = ASSIGNMENT_DIR / "prompts"
DEFAULT_PROMPT_VERSION = "v2"
MODEL = "gemini-4-hydrogen"
API_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
API_REVISION = "2026-05-20"
INPUT_SOURCES = ("abstracts", "relevant-sections")
CONFLICT_TYPES = (
    "contradictory_results",
    "methodological_disagreement",
    "replication_failure",
    "definition_scope_mismatch",
    "effect_size_disagreement",
    "outdated_information",
)
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "conflicting_claim": {"type": "string"},
        "conflict_type": {"type": "string", "enum": list(CONFLICT_TYPES)},
        "explanation": {"type": "string"},
    },
    "required": ["conflicting_claim", "conflict_type", "explanation"],
    "additionalProperties": False,
}


# Build the prompts for all 12 runs.
def load_runs(prompt_version: str = DEFAULT_PROMPT_VERSION) -> list[tuple[Path, str]]:
    prompt_dir = PROMPT_DIR if prompt_version == "v1" else PROMPT_DIR / prompt_version
    templates = {
        name: Template((prompt_dir / f"{name}.txt").read_text(encoding="utf-8"))
        for name in ("direct", "compare")
    }
    runs = []
    pair_ids = set()
    for source in INPUT_SOURCES:
        files = sorted((ASSIGNMENT_DIR / "inputs" / source).glob("*.json"))
        current_ids = {path.stem for path in files}
        if len(current_ids) != 3 or (pair_ids and pair_ids != current_ids):
            raise ValueError("Both input folders must contain the same three paper pairs.")
        pair_ids = current_ids
        for path in files:
            pair = json.loads(path.read_text(encoding="utf-8"))
            if pair["pair_id"] != path.stem:
                raise ValueError(f"The pair ID does not match the filename in {path}.")
            texts = {
                paper: "\n\n".join(excerpt["text"] for excerpt in pair[paper]["excerpts"])
                for paper in ("paper_a", "paper_b")
            }
            if any(not text.strip() for text in texts.values()):
                raise ValueError(f"Missing paper text in {path}.")
            for strategy, template in templates.items():
                result_path = Path(source) / path.stem / f"{strategy}-model-response.json"
                runs.append((result_path, template.substitute(texts)))
    return runs


# Read the expected conflict type for each pair.
def load_gold_labels(pair_ids: set[str]) -> dict[str, str]:
    labels = {}
    paper_pairs = ASSIGNMENT_DIR.parents[1] / "paper-pairs"
    for path in sorted(paper_pairs.glob("*/gold-label.json")):
        label = json.loads(path.read_text(encoding="utf-8"))
        pair_id = label["pair_id"]
        if pair_id not in pair_ids:
            continue
        if pair_id in labels:
            raise ValueError(f"More than one gold label for {pair_id}.")
        conflict_type = label["conflict_type"]
        if conflict_type not in CONFLICT_TYPES:
            raise ValueError(f"Unknown conflict type in {path}.")
        labels[pair_id] = conflict_type
    missing = pair_ids - labels.keys()
    if missing:
        raise ValueError(f"Missing gold labels for {', '.join(sorted(missing))}.")
    return labels


# Send a prompt to Gemini and return its response.
def ask_gemini(api_key: str, prompt: str) -> dict:
    data = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": ANSWER_SCHEMA,
        },
    }
    request = Request(
        API_URL,
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json", "Api-Revision": API_REVISION},
    )
    request.add_unredirected_header("x-goog-api-key", api_key)
    try:
        with urlopen(request, timeout=90) as response:
            return json.load(response)
    except HTTPError as error:
        error.close()
        raise RuntimeError(f"Gemini returned HTTP {error.code}.") from None
    except (URLError, HTTPException, TimeoutError):
        raise RuntimeError("Could not get a reply from Gemini.") from None
    except ValueError:
        raise RuntimeError("Gemini sent a reply in the wrong format.") from None


# Get the final answer from the API response.
def model_text(interaction: dict) -> str:
    if interaction.get("status") != "completed":
        raise ValueError("Gemini did not complete the request.")
    output = next(
        (step for step in reversed(interaction.get("steps", [])) if step["type"] == "model_output"),
        {},
    )
    return "".join(
        part["text"] for part in output.get("content", []) if part["type"] == "text"
    )


# Check the answer and return its conflict type.
def validate_answer(text: str) -> str:
    answer = json.loads(text)
    if not isinstance(answer, dict) or answer.keys() != ANSWER_SCHEMA["properties"].keys():
        raise ValueError("The answer must have exactly the three JSON fields.")
    if any(not isinstance(value, str) or not value.strip() for value in answer.values()):
        raise ValueError("Every field must contain text.")
    conflict_type = answer["conflict_type"]
    if conflict_type not in CONFLICT_TYPES:
        raise ValueError("The conflict type is not in the list.")
    return conflict_type


# Save the answer or write an error file.
def save_answer(path: Path, interaction: dict) -> Optional[str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = ""
    try:
        text = model_text(interaction)
        conflict_type = validate_answer(text)
    except (ValueError, AttributeError, KeyError, TypeError) as error:
        message = str(error) if isinstance(error, ValueError) else "Unexpected API response."
        path.with_suffix(".error.json").write_text(
            json.dumps({"error": message, "response": text}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"  Invalid response: {message}", file=sys.stderr)
        return None
    path.write_text(text, encoding="utf-8")
    return conflict_type


# Send each group of requests and check the answers.
def run_requests(
    api_key: str,
    runs: list[tuple[Path, str]],
    run_dir: Path,
    workers: int,
    gold_labels: dict[str, str],
) -> tuple[int, int]:
    finished = 0
    valid_count = 0
    match_count = 0
    last_was_mismatch = False
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for start in range(0, len(runs), workers):
            group = runs[start:start + workers]
            requests = {
                executor.submit(ask_gemini, api_key, prompt): path for path, prompt in group
            }
            request_failed = False
            for request in as_completed(requests):
                path = requests[request]
                finished += 1
                last_was_mismatch = False
                print(f"[{finished}/{len(runs)}] {path}", flush=True)
                try:
                    interaction = request.result()
                except RuntimeError as error:
                    request_failed = True
                    print(f"  Error: {error}", file=sys.stderr)
                    continue
                predicted = save_answer(run_dir / path, interaction)
                if predicted is None:
                    continue
                expected = gold_labels[path.parent.name]
                match = predicted == expected
                last_was_mismatch = not match
                valid_count += 1
                match_count += match
                status = "Match" if match else "Mismatch"
                line_end = "\n" if match else "\n\n"
                print(f"  {status} | model: {predicted} | gold: {expected}", end=line_end, flush=True)
            if request_failed:
                break
    if not last_was_mismatch:
        print(flush=True)
    return valid_count, match_count


# Run the experiment from the command line.
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prompt-version", choices=("v1", "v2"), default=DEFAULT_PROMPT_VERSION,
        help="Version of both prompts (default: %(default)s).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ASSIGNMENT_DIR / "results",
        help="Where to save runs (default: Assignment 1 results/).",
    )
    parser.add_argument(
        "--workers", type=int, choices=(1, 2), default=2,
        help="Number of requests to send at once (default: 2).",
    )
    args = parser.parse_args()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        parser.error("Set the GEMINI_API_KEY environment variable first.")

    try:
        runs = load_runs(args.prompt_version)
        gold_labels = load_gold_labels({path.parent.name for path, _ in runs})
        args.output_dir.mkdir(parents=True, exist_ok=True)
        run_dir = Path(mkdtemp(prefix=f"run-{args.prompt_version}-", dir=args.output_dir))
        print(
            f"Model: {MODEL}\nPrompt version: {args.prompt_version}\n"
            f"Results: {run_dir}\nParallel requests: {args.workers}\n",
            flush=True,
        )
        valid_count, match_count = run_requests(api_key, runs, run_dir, args.workers, gold_labels)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Saved {valid_count}/{len(runs)} valid JSON answers.")
    print(f"Conflict type matches: {match_count}/{valid_count}.")
    return 0 if valid_count == len(runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
