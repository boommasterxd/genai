# Assignment 2: Grounding Conflict Detection with RAG

In Assignment 1, I chose abstracts and sections by hand to find disagreements between two scientific papers. Here I test whether automatic passage selection helps Gemini identify those disagreements. A Python script searches the full text of the same three paper pairs and saves relevant passages. The [comparison prompt](prompts/compare.txt) asks Gemini to name the disputed claim, classify the conflict and cite the evidence.

## Run the script

You need Python 3.11 or newer and an [API key from Google AI Studio](https://aistudio.google.com/apikey) with access to `gemini-4-hydrogen`. Run the commands below in Bash from the repo root and enter your key when prompted.

```bash
read -rsp 'Gemini API key: ' GEMINI_API_KEY
printf '\n'
export GEMINI_API_KEY
python3 assignments/assignment-2/src/run_experiment.py
```

## Retrieval variants

| Variant | Passages | Output folder (relative to Assignment 2) |
|---|---|---|
| `baseline` | top 5 chunks per paper | `inputs/retrieved/` |
| `expanded` | the same five chunks plus the immediate previous and next chunk of the same paper, without duplicates | `inputs/retrieved-expanded/` |
| `top15` | best 15 chunks per paper | `inputs/retrieved-top15/` |

```bash
python3 assignments/assignment-2/src/run_experiment.py --variant expanded
```

## Flags

| Flag | What it does |
| --- | --- |
| `--variant {baseline,expanded,top15}` | Picks the retrieval variant. The default is `baseline`. |
| `--workers {1,2}` | Sends one or two requests at a time. The default is two. |
| `--output-dir PATH` | Sets where to save the results. The default is `assignments/assignment-2/results/`. |
| `-h`, `--help` | Shows the flags. |

## Results

The script saves each run in a new `results/run-<variant>-<id>/` folder. Each paper pair gets a `compare-model-response.json` with the claim, the conflict type and the explanation. A `metadata.json` records the settings, the time, the Git revision when available, and hashes of the input and the prompt. The three original baseline runs have no metadata. The script compares the conflict types with the [gold labels](../../paper-pairs/), which are the reference answers. It also checks the citation labels. You still need to check whether the passages support each claim.

## Rebuild the inputs

You can rebuild the inputs with `src/retrieve.py`. The script reads the six PDFs with `pypdf` and splits the text inside each page and section, with 384 tokens per chunk and 48 tokens of overlap. It downloads the embedding model `BAAI/bge-base-en-v1.5` on first use. Then it stores the chunks in an in-memory Chroma database per paper and searches with cosine similarity. Both papers of a pair use the same query.

```bash
# Run these commands from the repo root in a fresh environment.
# Differing existing files are protected. Use --output-dir PATH to save a separate copy.
python3.14 -m venv "$HOME/.venvs/genai-rag"
source "$HOME/.venvs/genai-rag/bin/activate"
python -m pip install torch==2.15.0 pypdf==7.3.1 \
  sentence-transformers==6.3.0 transformers==5.22.2 \
  langchain-core==1.9.2 langchain-chroma==1.2.0 \
  chromadb==1.5.9 tqdm==4.70.1
python assignments/assignment-2/src/retrieve.py --variant baseline
python assignments/assignment-2/src/retrieve.py --variant expanded
python assignments/assignment-2/src/retrieve.py --variant top15
```
