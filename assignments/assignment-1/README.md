# Assignment 1: Detecting Scientific Conflicts with Prompting

Each run tests a direct prompt and a comparison prompt on three paper pairs. The direct prompt asks Gemini what the two papers disagree on. The comparison prompt asks Gemini to compare the studies first. Each run sends separate requests with the abstracts and with selected sections. One run sends 12 Gemini requests in total.

## Run the script

You need Python 3.9 or newer and an [API key from Google AI Studio](https://aistudio.google.com/apikey) with access to `gemini-4-hydrogen`. Python already includes everything the script needs.

Open Bash in the main folder of the repo. Enter your key when asked and run the script:

```bash
read -rsp 'Gemini API key: ' GEMINI_API_KEY
printf '\n'
export GEMINI_API_KEY
python3 assignments/assignment-1/src/run_experiment.py
```

If you use `uv`, put `GEMINI_API_KEY=your_key` in a `.env` file in the main folder of the repo. Git ignores this file. Use this command to load it:

```bash
command uv run --no-project --env-file .env python3 assignments/assignment-1/src/run_experiment.py
```

## Prompt versions

The script uses the [V2 direct prompt](prompts/v2/direct.txt) and the [V2 comparison prompt](prompts/v2/compare.txt) by default. To use the [V1 direct prompt](prompts/v1/direct.txt) and the [V1 comparison prompt](prompts/v1/compare.txt), run:

```bash
python3 assignments/assignment-1/src/run_experiment.py --prompt-version v1
```

## Flags

| Flag | What it does |
| --- | --- |
| `--prompt-version {v1,v2}` | Picks the version of both prompts. The default is `v2`. |
| `--workers {1,2}` | Sends one or two requests at a time. The default is two. |
| `--output-dir PATH` | Sets where to save the results. The default is `assignments/assignment-1/results/`. |
| `-h`, `--help` | Shows the flags. |

## Results

The script saves each run in a new `run-v1-*` or `run-v2-*` folder. Under `abstracts/` and `relevant-sections/`, each paper pair has its own folder with `direct-model-response.json` and `compare-model-response.json`.

The script first checks whether each reply has the expected JSON format. For each reply that passes, the terminal shows the conflict type from Gemini and the type from the [gold label](../../paper-pairs/). The gold label is the saved reference answer. At the end, the script shows how many conflict types match.
