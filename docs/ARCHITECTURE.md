# LogPulse architecture

This document describes the system as of 8 Dec 2026: the live early-warning system (Milestone 2 → 3),
the investigation agents with RAG, web search and correlation (Milestone 3), and the older per-log analysis.
`docs/IMPLEMENTATION.md` is the earlier handover and still describes the per-log agents in detail.

**Contents:** 1 Overview · 2 Running it · 3 Code map · 4 Early-warning system · 5 Investigation agents ·
6 Database · 7 Results · 8 Limits and honest claims · 9 Next steps

---

## 1. Overview

```mermaid
flowchart LR
    subgraph Offline["Offline, once (training days 1-89)"]
        P[Parsed BGL log] --> T[train.py<br/>Random Forest<br/>+ calibration]
        T --> L[library.py<br/>chains of events]
        P --> K[knowledge.py<br/>message types,<br/>incident summaries]
    end
    subgraph DB["PostgreSQL + pgvector (Docker)"]
        C[(chains)]
        KN[(knowledge)]
        W[(warnings,<br/>live_windows, runs)]
        WC[(web_cache)]
    end
    L --> C
    K --> KN
    subgraph Live["Live: replay of days 90+, one graph run per 5-minute window"]
        R[Log Reader] --> PR[Precursor] --> S[Similarity] --> CO[Correlator] --> A[Advisor] --> PU[Publisher]
    end
    C <--> S
    PU --> W
    subgraph Chat["Milestone 3: investigation, one graph run per question"]
        RE[Retriever] -.warning in focus.-> CR[Correlator]
        RE -.web on.-> WR
        RE -.otherwise.-> AN
        CR -.web on.-> WR[Web Researcher]
        CR -.otherwise.-> AN
        WR --> AN[Answerer, Gemini] --> SK[Skeptic]
        SK -.unbacked claims, once.-> AN
    end
    KN <--> RE
    KN <--> CR
    W --> RE
    WR <--> WC
    WR <--> G[Gemini +<br/>Google Search]
    W --> D1[Dashboard:<br/>Live early warnings]
    SK --> D2[Dashboard:<br/>Investigate chat]
```

Three ideas run through the whole design:

1. **Code decides, the LLM explains.** Warnings, risk levels and correlations are computed by code and are
   reproducible. Gemini only writes answers in the chat, and the Skeptic drops every claim whose numbers,
   times or names are not in the evidence it cites.
2. **No look into the future.** The model trains on days 1-89; the live replay starts on day 90. A stored
   chain is searchable only after its outcome was known (`known_at`). Labels are read only by `train.py`,
   `library.py`, `knowledge.py` (incident records) and `evaluate.py`.
3. **Risk, not prophecy.** BGL failures are hard to foresee (section 7), so a warning says how much more
   likely a failure is than usual, never that one will happen.

---

## 2. Running it

```powershell
# once
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt -r requirements-agent.txt -e .
copy .env.example .env            # then put GEMINI_API_KEY in .env
docker compose up -d              # PostgreSQL + pgvector on port 55432

# build the models and the database (about 3 minutes)
.venv\Scripts\python -m logpulse.early_warning.train       # Random Forest, thresholds, calibration
.venv\Scripts\python -m logpulse.early_warning.library     # chain library -> pgvector
.venv\Scripts\python -m logpulse.investigate.knowledge     # message types + incidents -> pgvector

# live demo: two terminals
.venv\Scripts\python -m logpulse.early_warning.replay --hours 24 --speed 600
.venv\Scripts\streamlit run app/dashboard.py              # pages: Live early warnings, Investigate

# checks
.venv\Scripts\python -m logpulse.early_warning.evaluate RUN_ID
.venv\Scripts\python -m logpulse.investigate.agents "Why is R24-M0 at risk?" --run RUN_ID
.venv\Scripts\python -m pytest
```

### LangGraph Studio
All six graphs can be run and inspected step by step in LangGraph Studio:

```powershell
.venv\Scripts\langgraph dev      # opens https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
```

`langgraph.json` lists the graphs; `src/logpulse/studio.py` builds them and documents an example input for
each (`full_workflow`, `early_warning`, `investigation`, `log_analysis`, `log_chat`, `day1_batch`).

`full_workflow` is the whole Milestone 3 system in one graph, with the two graphs as expandable subgraphs:
`early_warning` (one 5-minute window) → if any Medium/High warning, `pick_warning` (the riskiest one, as the
dashboard's Investigate button does) → `investigation` → end. Example input:
`{"window_start": "2005-09-21T01:15:00Z", "use_web": false}`.

The investigation graph routes on its state: the Correlator runs only when a live warning is in focus, the
Web Researcher only when web search is on and there are messages to search for, and the Skeptic sends the
claims it rejects back to the Answerer once for a rewrite (`retry`, `sent_back`, `kept`). Every graph's state is
plain data, so Studio can save and show it: the per-log graphs keep their `Toolbox` in a registry and the
state holds its key (`analyst.box_of`), and the early-warning `Monitor` holds the lines and feature rows.
Warnings raised from Studio go to the run `studio`, visible on the dashboard. `day1_batch` needs the raw
datasets in `data/raw/`.

The parsed BGL files (`data/processed/bgl_*.parquet`) must exist; `python -m logpulse.parse.pipeline bgl`
makes them from the raw log. Port 55432 is used because a local PostgreSQL often holds 5432/5433.

---

## 3. Code map

### New: `src/logpulse/early_warning/` (live early warning, BGL)

| File | What it does |
|---|---|
| `config.py` | Every setting: windows, lags, horizon, split day, risk levels, database URL |
| `features.py` | Events → one row per (5-minute window, midplane): message-type counts for windows t, t-1, t-2, plus system context |
| `chains.py` | Turns the forest's decision-path credits into an ordered chain of events, and the chain into text for embedding |
| `model.py` | `Predictor`: score, calibrate to failure rates, find candidates with their chains |
| `train.py` | Labels → targets; out-of-fold scores; watch threshold; calibration; final forest; honest report |
| `library.py` | Stores every out-of-fold candidate chain of the training days, with what followed, in pgvector |
| `embed.py` | MiniLM (384 numbers) with ONNX, locally |
| `store.py` | PostgreSQL schema and queries: chains, runs, live windows, warnings |
| `risk.py` | Model probability + outcomes of similar chains → probability, lift, High/Medium/Low |
| `agents.py` | The live LangGraph: Log Reader → Precursor → Similarity → Correlator → Advisor → Publisher |
| `replay.py` | Streams unseen BGL days window by window through the agents |
| `evaluate.py` | Scores a run's warnings against labels, next to chance |

### New: `src/logpulse/investigate/` (Milestone 3)

| File | What it does |
|---|---|
| `knowledge.py` | Embeds the 537 message types and 242 past incident summaries into pgvector; search |
| `web.py` | Gemini with built-in Google Search; sends only cleaned message text; caches answers |
| `agents.py` | The chat LangGraph: Retriever → (Correlator) → (Web Researcher) → Answerer ⇄ Skeptic |

### Dashboard: `app/`

| Page | What it shows |
|---|---|
| `dashboard.py` | The earlier per-log pages: explore a log, agent analysis, about. Its old "Ask" page is now the Investigate chat |
| `pages/1_Live_early_warnings.py` | Run clock, error chart with warning markers, open warnings (refreshed every 3 s), earlier warnings with chain, similar chains, correlation and actions |
| `pages/2_Investigate.py` | The chat: agent steps, claims with evidence IDs, sources found online, dropped claims |

### Reused from before
`parse/` (BGL parsing, unchanged), `advise/rules.py` (actions), `advise/checks.py` (the Skeptic),
`advise/llm.py` (Gemini calls), `eval/episodes.py` (system-wide failure episodes).

### Kept but no longer central
`agents/analyst.py` and `agents/tools.py` (per-log analysis of uploaded logs, still on dashboard pages 1-2),
`detect/forest.py` (the detection model), `advise/store.py` (the old Chroma database), the Day 1 graph
(`agents/graph.py`, `parser_agent.py`, `detective_agent.py`) and the old detectors in `detect/`.

---

## 4. Early-warning system

### 4.1 Features: the chain the model reads
One row per midplane that logged something in a 5-minute window. Columns:

- for window t, t-1 and t-2: count of each of the ~530 message types of the training days, all lines,
  error lines and number of message types → the **chain**;
- system context: lines, error lines and active midplanes in window t, and system error lines in the
  last 1, 6 and 24 hours, because 95% of BGL failures hit many midplanes at once.

Counts go in as log(1 + count). The live stream calls the same `features.build` as training.

### 4.2 Target and training
- **Failure episode:** alert lines on one midplane, less than 30 minutes apart.
- **Target:** a midplane that is not failing (no alert line in the last 30 minutes) starts an episode
  within the next 60 minutes. Rows of midplanes that are already failing are left out.
- **Out-of-fold scores:** days 1-89 in 5 time blocks; each block scored by a forest trained on the other 4.
- **Watch threshold:** the highest score that still keeps 60% of real precursors (0.41).
- **Calibration:** isotonic regression maps a score to the failure rate seen out of fold.
- **Final model:** 300 trees, `min_samples_leaf=3`, balanced classes, on all of days 1-89.

### 4.3 The chain of events
For a candidate row, `shap.TreeExplainer(...).shap_values(x, approximate=True)` walks each tree's decision
path and credits every split's change in the failure score to the feature it tested (Saabas). Each feature
belongs to a window, so the positive credits per window, oldest first, form the chain, for example:

```
10-15 min before:  Node card status: no ALERTs are active ...
5-10 min before:   EndServiceAction <*> performed upon <*> by root; Can not get assembly information for node card
last 5 min:        error lines; ciod: failed to read message prefix ...
background:        system error lines, last 24 h
```

The text of the chain (numbers, addresses and node names removed) is embedded for the similarity search.

### 4.4 The chain library
Every out-of-fold candidate of days 1-89 (6,879 chains, 922 followed by a failure) is stored with its outcome,
minutes to failure and failure type. Storing the false alarms too is deliberate: a live chain that resembles
many harmless past chains gets a low risk.

### 4.5 The live agents (one LangGraph run per closed window)

| Agent | LLM | Job |
|---|---|---|
| Log Reader | no | Keeps the last 15 minutes of lines and 24 hours of system totals; builds feature rows |
| Precursor | no | Random Forest score per active midplane; candidates at or above the watch threshold, with chains |
| Similarity | no | pgvector search for the 10 closest past chains known by now; risk |
| Correlator | no | Groups this window's Medium/High candidates: midplanes at risk, first to warn, shared messages, local or system-wide |
| Advisor | no | Actions from the rule table; plain-English summary |
| Publisher | no | Opens a warning, or updates the open one of that midplane (its level never drops while open); closes warnings after 30 quiet minutes; records the window |

The graph skips Similarity → Advisor when no midplane is a candidate.

### 4.6 Risk
```
probability = (failures among similar chains + 5 × model probability) / (similar chains + 5)
lift        = probability / usual rate (4.4%, the training days' rate)
level       = High if lift ≥ 3, Medium if lift ≥ 1.5, else Low (not published)
```
Chains with cosine similarity below 0.6 do not count.

---

## 5. Investigation agents (Milestone 3)

One LangGraph run per chat question. Every result is stored as evidence (E1, E2, ...).

| Agent | LLM | Tools (evidence) |
|---|---|---|
| Retriever | no | `search_message_types`, `search_past_incidents` (RAG on `knowledge`), `get_live_warnings` (the run's warnings), `get_log_lines` (raw lines of the closest message types, from the parsed log, before the run's clock) |
| Correlator | no | `get_warning` (the warning in focus, with chain and similar chains), `find_similar_incidents` (RAG with the chain text), `build_timeline` (midplanes warned within an hour, in order), `suggest_actions` |
| Web Researcher | Gemini + Google Search | `search_web`: what is said online about the focus messages, with sources |
| Answerer | Gemini | 2-6 claims, each citing evidence IDs. Without Gemini, claims are filled in by code |
| Skeptic | no | `advise/checks.verify`: drops claims whose numbers, times or midplane names are not in the cited evidence |

**Focus:** the warning the user clicked; otherwise the latest warning of a midplane named in the question;
otherwise the first open warning.

**What goes online:** only cleaned message text (no numbers, IP addresses, node or midplane names), framed as
"IBM Blue Gene/L supercomputer log messages: ...". Results are cached in `web_cache`. They are posts found
online, not verified fixes, and the chat says so.

**What goes to Gemini (Answerer):** the evidence (message texts, counts, times, midplane names). The dashboard
has a switch to turn Gemini off.

---

## 6. Database

PostgreSQL 16 with pgvector 0.8 (`docker-compose.yml`, image `pgvector/pgvector:pg16`, port 55432,
volume `pgdata`). Schemas are created by `store.migrate` and `knowledge.migrate`.

| Table | Rows | Contents |
|---|---|---|
| `chains` | 6,879 | component, window, `known_at`, forest score, failed, minutes to failure, failure type, chain (JSON), chain text, `vector(384)` with an HNSW cosine index |
| `knowledge` | 779 | kind (`message` or `incident`), ref, title, embedded text, meta (JSON), `vector(384)` with an HNSW cosine index |
| `runs` | per replay | source, speed, simulated clock, status |
| `live_windows` | per window | lines, error lines, active midplanes, candidates, top risk |
| `warnings` | per warning | midplane, level, opened/updated/closed (log time), probability, lift, evidence (JSON), actions, summary |
| `web_cache` | per query | query sent, summary, sources, model |

---

## 7. Results

### 7.1 How predictable BGL failures are
Measured before building, on days 90+ (never used in training):

| Question | Ranking quality (AUC) | Chance |
|---|---|---|
| Will this midplane fail within the hour, from its own chain? | about 0.50 | 0.50 |
| Same, with system context (final model), out of fold on days 1-89 | 0.74 | 0.50 |
| Same, final model on days 90+ | **0.53** | 0.50 |
| Will a failure start anywhere within 1, 3, 6 or 12 hours? | 0.56-0.60 | 0.50 |

Why: **95%** of midplane failure episodes start together with failures on at least 5 other midplanes, and
in **85%** the failing midplane logged nothing in the 15 minutes before. Most BGL failures come out of
silence and system-wide. The earlier vector-database risk also scored chance (AUC 0.53) for this question.

### 7.2 The live system on 30 unseen days (1-30 Sep 2005, run `eval-30d`)

| Level | Warnings | Followed by a failure on that midplane within the hour | Chance | Lift |
|---|---|---|---|---|
| High | 199 | 2.5% | 3.1% | **0.8×** |
| Medium | 62 | 6.5% | 3.1% | 2.1× (few warnings) |

Of 3,798 midplane failure episodes in the period, 0.3% had a warning in the hour before.
**The early-warning system does not predict BGL failures better than chance.** The High warnings come in
system-wide bursts driven by the 24-hour context, which helped inside the training days but did not carry over.

### 7.3 What does work
- The pipeline end to end: replay → agents → Postgres → dashboard, about 0.1 s per window.
- Explanations: each warning has its chain from the decision paths, similar past chains with outcomes,
  correlation and actions.
- The chat: RAG over message types and incidents, correlation with past incidents, cited answers checked by
  the Skeptic.
- From the earlier work (`docs/IMPLEMENTATION.md`): **detection** of failures as they start (precision 0.91,
  recall 1.00 on days 90+), user limits on rising metrics, stuck OpenStack VMs (4 of 4).

---

## 8. Limits and honest claims

- Say "risk compared with the usual rate", never "will fail". Section 7.2 is the real performance.
- The usual rate in the risk formula is the training days' 4.4%; on September 2005 it was 3.1%.
- The incident summaries and chain outcomes come from the BGL alert labels, standing in for an operator's
  incident records. They are not visible to the live features.
- Web search: **Google Search grounding returned "quota used up" on this API key's free tier during testing**,
  while plain Gemini calls worked. The chat then says "web search unavailable" and answers without it. A
  key with billing enabled is needed for the web results.
- The chain is the forest's attribution, not proven cause. "May", not "because".
- Only BGL has a trained model. OpenStack and other logs use the per-log checks of `agents/analyst.py`.

---

## 9. Next steps

1. Enable billing on the Gemini key (or choose another search API) so the Web Researcher returns sources.
2. Better prediction targets for BGL, measured against chance first: failure type, duration or spread once
   the first alert lines appear.
3. Feed the live OpenStack checks (stuck VMs, traffic drop, slow responses) into the same warnings table.
4. Retire the Day 1 graph and Chroma once the dashboard pages 1-2 no longer need them.
5. Docker image for the app itself (the database already runs in Docker).
