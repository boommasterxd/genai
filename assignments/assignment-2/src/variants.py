"""Retrieval settings shared by both Assignment 2 scripts."""

from pathlib import Path


ASSIGNMENT_DIR = Path(__file__).resolve().parents[1]
INPUT_DIRS = {
    "baseline": ASSIGNMENT_DIR / "inputs/retrieved",
    "expanded": ASSIGNMENT_DIR / "inputs/retrieved-expanded",
    "top15": ASSIGNMENT_DIR / "inputs/retrieved-top15",
}
TOP_K = {"baseline": 5, "expanded": 5, "top15": 15}
MODEL = "BAAI/bge-base-en-v1.5"
CHUNK_SIZE = 384
OVERLAP = 48
