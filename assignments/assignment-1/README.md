# Assignment 1: Detecting Scientific Conflicts with Prompting

The script asks Gemini to find the main disagreement in three paper pairs. It runs a direct prompt and a comparison prompt on the abstracts and on selected sections, for 12 requests in total.

## Run the script

You need Python 3.9 or newer and an [API key from Google AI Studio](https://aistudio.google.com/apikey) with access to `gemini-4-hydrogen`. The script uses the Python standard library.

Open Bash in the repository root. Enter your key when asked and run the script:

```bash
read -rsp 'Gemini API key: ' GEMINI_API_KEY
printf '\n'
export GEMINI_API_KEY
python3 assignments/assignment-1/src/run_experiment.py
```

If you use `uv`, you can put `GEMINI_API_KEY=your_key` in a local `.env` file at the repository root and load it when starting the script. Git ignores this file.

```bash
command uv run --no-project --env-file .env python3 assignments/assignment-1/src/run_experiment.py
```

## Flags

| Flag | What it does |
| --- | --- |
| `--workers {1,2}` | Sends one request at a time or two in parallel. Defaults to two. |
| `--output-dir PATH` | Sets the parent folder for the results. Defaults to `assignments/assignment-1/results/`. |
| `-h`, `--help` | Shows the available flags. |

## Results

The script prints the path to the new results folder. Its name starts with `run-`. Under each text variant and paper pair, `direct-model-response.json` and `compare-model-response.json` contain Gemini's answers.

The terminal shows the model's conflict type and the [gold-label](../../paper-pairs/) conflict type for each valid answer. The final count shows how often the two labels match.
