# System B: vector database and LLM agent (BGL)

Gemini gets a goal and a set of tools and decides which to call. One tool searches a database of 696 past incidents. A code check removes any claim whose numbers, node names or citations are not in the evidence.

## 1. Set up (Python 3.11 or newer)

Mac / Linux:
```bash
git clone https://github.com/Prashanth-Adibhatla/Bosch-AI-Hackathon.git
cd Bosch-AI-Hackathon
git checkout -b llm-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-agent.txt -e .
```

Windows (PowerShell): same, but use these two lines for the environment:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

## 2. Copy the data

Put these files, sent by System C, into `data/processed/`. Do not parse the logs again.
- `bgl_incident_history.json` (vector database)
- `bgl_events.parquet`, `bgl_templates.parquet` (semantic scores)
- `bgl_labels_EVAL_ONLY.parquet` (only for checking scores)

## 3. Build the database

```bash
python -m logpulse.advise.store
```
The first run downloads the embedding model (about 80 MB). There is nothing to train.

## 4. Try the agent without an LLM

```bash
python -m logpulse.agents.analyst data/samples/demo/7_synthetic_server_cpu_failure.log --limit "cpu above 80" --no-llm
```

## 5. Connect Gemini

Create a key at https://aistudio.google.com, then a file named `.env` in the project folder with `GEMINI_API_KEY=your-key`.
Git ignores `.env`. Never put the key in code. Incident log lines are sent to Google, which may use free-tier requests to
improve its products. That is fine for this public dataset, but not for private logs.

```bash
python -m logpulse.agents.analyst data/samples/demo/7_synthetic_server_cpu_failure.log
python -m logpulse.agents.analyst data/samples/demo/6_synthetic_server_cpu_rising.log --ask "My CPU crashes above 80%. Any early warnings?"
```
If the API cannot be used, the agent says why and runs the tools in a fixed order. It tries four Gemini models in turn, starting with `gemini-3.5-flash-lite`; set `LOGPULSE_MODEL` (comma-separated) to change them.

## 6. Write the semantic scores and check

```bash
python -m logpulse.detect.semantic
python -m logpulse.eval.score_file data/scores/semantic_bgl.parquet
python -m logpulse.eval.retrieval
```
Results on days 30-90: semantic scores alone F1 0.63; filter alone 0.836; together 0.837.
The database risk recognises failures **already under way** (AUC 0.94), but for failures **in the next hour** it is at chance level (0.53).
Do not present it as failure prediction. Both checks have `--final` for days 90+: run it once, after all settings are fixed.

## 7. Send back to System C

Push the code changes on branch `llm-agent`, and share `data/scores/semantic_bgl.parquet` directly (git ignores it).
The dashboard calls `logpulse.agents.analyst.stream(box, question)`. BGL logs also need `models/forest_bgl.joblib` (git ignores it).

## Where things are
| File | Job |
|---|---|
| `advise/store.py` | Vector database: build, search. Only incidents whose outcome was already known are returned for an incident |
| `advise/risk.py` | High / Medium / Low from counting similar incidents |
| `advise/rules.py` | Suggested next steps (written by hand) |
| `advise/llm.py` | One Gemini turn with tools |
| `advise/checks.py` | The Skeptic: checks every claim |
| `agents/tools.py` | The 12 tools |
| `agents/analyst.py` | The agents, LangGraph flow and command line |
