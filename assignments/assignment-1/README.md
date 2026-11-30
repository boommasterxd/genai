# Assignment 1: Detecting Scientific Conflicts with Prompting

The script asks Gemini what three pairs of papers disagree on. It uses a [direct prompt](prompts/direct.txt) and a [comparison prompt](prompts/compare.txt). For each pair, it tests both prompts with the abstracts and with parts of the papers. It sends 12 requests in total.

## Run the script

You need Python 3.9 or newer and an [API key from Google AI Studio](https://aistudio.google.com/apikey) with access to `gemini-4-hydrogen`. The script uses the Python standard library.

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

## Flags

| Flag | What it does |
| --- | --- |
| `--workers {1,2}` | Sends one or two requests at a time. The default is two. |
| `--output-dir PATH` | Sets where to save the results. The default is `assignments/assignment-1/results/`. |
| `-h`, `--help` | Shows the flags. |

## Results

The script makes a new folder for each run and shows where it is. It saves results in `abstracts/` and `relevant-sections/`. Each of these has one folder per paper pair. In each pair folder, `direct-model-response.json` and `compare-model-response.json` hold Gemini's answers.

For each valid answer, the terminal shows the conflict type from Gemini and the type from the [gold label](../../paper-pairs/). At the end, it shows how many times the two match.
