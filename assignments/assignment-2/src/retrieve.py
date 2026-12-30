"""Retrieve passages from both papers in all three pairs."""

import argparse
import json
import re
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Iterator, Optional
from uuid import uuid4

import torch
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm
from transformers import PreTrainedTokenizerBase

from variants import ASSIGNMENT_DIR, CHUNK_SIZE, INPUT_DIRS, MODEL, OVERLAP, TOP_K

if TYPE_CHECKING:
    from chromadb.api import ClientAPI


ROOT_DIR = ASSIGNMENT_DIR.parents[1]
INPUT_DIR = ROOT_DIR / "assignments/assignment-1/inputs/abstracts"
EXCLUDED = ("Front matter", "References")
HEADERS = (
    "Published as a conference paper at ICLR",
    "From Memorization to Parameter Interference",
    "Impact of Expert Training Duration on Model Merging",
)

# Use the same question for both papers in each pair.
QUERIES = {
    "schaefer-pair1": (
        "How does task vector orthogonality or cosine similarity relate to "
        "model merging performance?"
    ),
    "schaefer-pair2": "How does expert training duration affect the performance of TIES-Merging?",
    "schaefer-pair3": (
        "How do similarity-based and random grouping of experts or blocks compare "
        "in model merging accuracy?"
    ),
}


# Use the first GPU that can run a calculation or fall back to the CPU.
def select_device() -> str:
    for name in ("cuda", "xpu"):
        backend = getattr(torch, name, None)
        if backend is None or not backend.is_available():
            print(f"Skipping {name}: unavailable")
            continue
        try:
            (torch.ones(1, device=name) + 1).item()
            label = "ROCm" if name == "cuda" and torch.version.hip else name.upper()
            print(f"{name}: {backend.get_device_name(0)} ({label})")
            return name
        except RuntimeError as error:
            print(f"Skipping {name}: {error}")
    print("cpu: CPU (PyTorch)")
    return "cpu"


# Use the same model for the paper passages and the search question.
class PaperEmbeddings(Embeddings):
    def __init__(self) -> None:
        self.model = SentenceTransformer(MODEL, device=select_device())

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(
            texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False
        ).tolist()

    def embed_query(self, text: str) -> list[float]:
        query = "Represent this sentence for searching relevant passages: " + text
        return self.embed_documents([query])[0]


# Check whether a line starts a new section or appendix.
def heading(line: str, dotted: bool, current: str) -> Optional[str]:
    if line.lower() in {"abstract", "references", "acknowledgments", "acknowledgements"}:
        return line.title()
    # The papers use either "3.2. Title" or "3.2 TITLE".
    pattern = r"([1-9A-K](?:\.\d+)*)\. [A-Z]" if dotted else r"([1-9A-K](?:\.\d+)*) [A-Z(]"
    match = re.match(pattern, line)
    if not match or (not dotted and not line.isupper()):
        return None
    number = match[1]
    # Distinguish initials in references and numbered lists from real headings.
    if current == "References" and not re.match(
        r"^A\.? (Additional|Experimental|EXTENDED|THE |WHICH)", line
    ):
        return None
    if number[0].isalpha() and not current.startswith(("References", "Appendix")):
        return None
    if number[0].isdigit() and current.startswith("Appendix"):
        return None
    return f"Section {number}" if number[0].isdigit() else f"Appendix {number}"


# Read the text of each section and keep its PDF page number.
def sections(path: Path) -> Iterator[tuple[int, str, str]]:
    reader = PdfReader(path)
    section = "Front matter"
    dotted = path.name.startswith(("horoi-", "kozodoi-", "li-"))
    for page_number, page in enumerate(reader.pages, 1):
        content = page.extract_text()
        if not content.strip():
            raise ValueError(f"No text in {path.name}, page {page_number}")
        lines = []
        for index, line in enumerate(content.splitlines()):
            line = line.strip()
            if not line or line == str(page_number):
                continue
            if index == 0 and (line.startswith(HEADERS[0]) or line in HEADERS[1:]):
                continue
            title = heading(line, dotted, section)
            if title:
                if lines:
                    yield page_number, section, "\n".join(lines)
                section, lines = title, []
            lines.append(line)
        if lines:
            yield page_number, section, "\n".join(lines)


# Split each section into overlapping passages on the same page.
def chunks(path: Path, tokenizer: PreTrainedTokenizerBase) -> Iterator[Document]:
    for page, section, text in sections(path):
        text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text).replace("\n", " ")
        offsets = tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
        )["offset_mapping"]
        for start in range(0, len(offsets), CHUNK_SIZE - OVERLAP):
            end = min(start + CHUNK_SIZE, len(offsets))
            left, right = offsets[start][0], offsets[end - 1][1]
            # Keep whole words when a token boundary falls inside a word.
            while left > 0 and text[left - 1].isalnum() and text[left].isalnum():
                left -= 1
            while right < len(text) and text[right - 1].isalnum() and text[right].isalnum():
                right += 1
            passage = text[left:right]
            metadata = {
                "pdf_path": str(path.relative_to(ROOT_DIR)),
                "page": page,
                "section": section,
            }
            yield Document(page_content=passage, metadata=metadata)
            if end == len(offsets):
                break


# Start Chroma in memory without reading the project's .env file.
def create_client() -> "ClientAPI":
    # Chroma checks the working directory for .env during import.
    with TemporaryDirectory() as directory, chdir(directory):
        import chromadb
        from chromadb.config import Settings

        settings = Settings(
            _env_file=None,
            anonymized_telemetry=False,
            chroma_api_impl="chromadb.api.rust.RustBindingsAPI",
        )
        return chromadb.EphemeralClient(settings)


# Keep each hit with its immediate neighbors, in order of the first matching window.
def expand_hits(documents: list[Document], hits: list[tuple[Document, float]]) -> list:
    distances = {doc.metadata["index"]: distance for doc, distance in hits}
    selected = {}
    for index in distances:
        for position in range(max(0, index - 1), min(len(documents), index + 2)):
            doc = documents[position]
            if doc.metadata["section"] not in EXCLUDED:
                selected[position] = (doc, distances.get(position))
    return list(selected.values())


# Search one paper at a time so each paper gets the same number of primary hits.
def retrieve(paper: dict, query: str, encoder: PaperEmbeddings, client: "ClientAPI",
             variant: str = "baseline") -> dict:
    from langchain_chroma import Chroma

    path = ROOT_DIR / paper["pdf_path"]
    documents = list(chunks(path, encoder.model.tokenizer))
    for index, doc in enumerate(documents):
        doc.metadata["index"] = index
    store = Chroma(
        client=client,
        collection_name=f"rag-{uuid4().hex}",
        embedding_function=encoder,
        collection_configuration={"hnsw": {"space": "cosine"}},
    )
    store.add_documents(documents)
    # Index every page, but keep author lists and bibliographies out of the evidence.
    hits = store.similarity_search_with_score(
        query, k=TOP_K[variant],
        filter={"section": {"$nin": list(EXCLUDED)}},
    )
    if len(hits) != TOP_K[variant]:
        raise ValueError(f"Too few hits in {path.name}.")
    if variant == "expanded":
        hits = expand_hits(documents, hits)
    excerpts = []
    for doc, distance in hits:
        # A neighbor added for context has no retrieval score.
        score = None if distance is None else float(1.0 - distance)
        # Floating figures and tables may appear above the section they belong to.
        captions = re.findall(r"\b(?:Figure|Table) \d+(?=[:.]\s+[A-Z])", doc.page_content)
        source = ", ".join(dict.fromkeys(captions)) or doc.metadata["section"]
        excerpts.append({
            "location": f"{source}, p. {doc.metadata['page']}",
            "section": doc.metadata["section"],
            "score": score,
            "text": doc.page_content,
        })
    tqdm.write(f"{path.name}: {len(documents)} chunks, {len(hits)} hits")
    return {"title": paper["title"], "pdf_path": paper["pdf_path"], "excerpts": excerpts}


# Save the retrieved passages in one JSON file per pair.
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=INPUT_DIRS, default="baseline")
    parser.add_argument("--output-dir", type=Path, help="Write a separate copy of the inputs.")
    args = parser.parse_args()
    output = args.output_dir or INPUT_DIRS[args.variant]
    client = create_client()
    encoder = PaperEmbeddings()
    output.mkdir(parents=True, exist_ok=True)
    with tqdm(total=2 * len(QUERIES), unit="paper", desc="Index and retrieve") as progress:
        for pair_id, query in QUERIES.items():
            # Only the titles and PDF paths come from Assignment 1.
            path = INPUT_DIR / f"{pair_id}.json"
            pair = json.loads(path.read_text(encoding="utf-8"))
            result = {"pair_id": pair_id, "query": query}
            for key in ("paper_a", "paper_b"):
                result[key] = retrieve(pair[key], query, encoder, client, args.variant)
                progress.update()
            target = output / path.name
            data = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
            if target.exists():
                if target.read_bytes() != data.encode("utf-8"):
                    parser.error(f"{target} differs. Use --output-dir to save a new copy.")
                tqdm.write(f"Verified {target.name}")
            else:
                with target.open("x", encoding="utf-8") as file:
                    file.write(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
