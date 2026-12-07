# System B: vector database and LLM agent (BGL)

The database stores 696 past incidents. For an incident, the agent finds similar earlier ones, counts what happened
after them, and Claude explains it. A code check removes any claim whose numbers, node names or citations are not in the evidence.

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
python -m logpulse.advise.agent A-0500 --no-llm
```

## 5. Connect Claude

Either sign in with the Anthropic CLI (`ant auth login`, needs a Claude Console account), or create a file named `.env`
in the project folder with `ANTHROPIC_API_KEY=your-key`. Git ignores `.env`. Never put the key in code.
API use is billed separately from a Claude subscription. Incident log lines are sent to the API.

```bash
python -m logpulse.advise.agent A-0500
python -m logpulse.advise.agent A-0500 --question "Has this happened before?"
python -m logpulse.advise.agent --question "Which incidents had memory errors?"
```
If the API cannot be used, the agent says why and shows the rule-based text. Set `LOGPULSE_MODEL` to use another Claude model.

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
The dashboard calls `logpulse.advise.agent.ask(incident_id, question)`.

## Where things are
| File | Job |
|---|---|
| `advise/store.py` | Vector database: build, search. Only incidents whose outcome was already known are returned for an incident |
| `advise/risk.py` | High / Medium / Low from counting similar incidents |
| `advise/rules.py` | Suggested next steps (written by hand) |
| `advise/llm.py` | Prompt and Claude call |
| `advise/checks.py` | Evidence IDs and the claim check |
| `advise/agent.py` | LangGraph flow and command line |
