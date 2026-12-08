# LogPulse: project guide for Claude and the team

Claude Code loads this file automatically when it is opened in this repo. In another chat, ask Claude to read it first.

**Status, 8 Dec 2026:** Milestones 1 and 2 are done; do not rebuild them. Left: Milestone 3 (correlate, predict, recommend) and the end-to-end demo, called Milestone 4 here.

**Before you start**
1. `git pull`, then run the tests (section 3).
2. For BGL logs, get the files that are not on GitHub (section 3).
3. Read `src/logpulse/agents/tools.py` and `src/logpulse/agents/analyst.py`.
4. Follow the rules in section 11. Keep this file up to date when the code changes.

**Other docs:** `docs/REPORT.md` (what was built and the results) · `docs/architecture.png` (diagram) · `docs/PRESENTATION.md` (demo script, judge questions)

**Contents:** 1 Project · 2 Status · 3 Setup · 4 Datasets · 5 Data files · 6 How it works · 7 Code map · 8 Agents and tools · 9 Detection · 10 Results · 11 Rules · 12 Milestone 3 · 13 Milestone 4 · 14 How to add a tool · 15 Known limits

---

## 1. Project

Bosch hackathon, 7-8 Dec 2026. Task: build AI agents that read historical logs, detect anomalies, correlate events, predict failures and recommend actions, with evidence.

**What LogPulse does today:** you give it a log and, if you like, your own limits ("my CPU crashes above 80%"). LLM agents choose tools, look for problems and early warnings, and back their claims with tool results.

**What the judges asked for after Day 1:**
- a real agent that uses tools
- one very good model instead of four combined ones
- limits set by the user

All three are built. The judges also want a multi-agent workflow in which an LLM decides what happens next. Today each agent chooses its own tools, but the order of the agents is fixed (section 12 has a proposal).

**Python or Spring Boot:** everything is in Python with LangGraph. The team has discussed Spring Boot for Milestones 3 and 4, mainly for LangGraph Studio. The official Studio works with Python graphs, so the recommendation is to stay in Python. The team has not made a final decision; ask before starting a Java version.

---

## 2. Status

| Bosch requirement | Status | Where |
|---|---|---|
| Load, parse and explore logs | Done | `parse/`, dashboard page 1 |
| Detect anomalies with evidence | Done | `detect/forest.py`, `agents/tools.py` |
| Log Analysis Agent | Done | Detective in `agents/analyst.py` |
| Early-warning signals | Done: user limits, new messages, stuck virtual machines | `detect/threshold.py`, `find_new_messages`, `detect/stuck.py` |
| Normal spikes against real problems | Done | `detect/service.py` |
| Questions in plain language | Done | Assistant, dashboard page 3 |
| Recommended actions | Basic: hand-written rules, no confidence or recovery time | `advise/rules.py` |
| Correlate events, timeline, what broke first | **Not built.** Only `compare_components` (who had problems first) | `correlate/` is empty |
| Predict incidents, High / Medium / Low risk | **Not built.** Only time-to-limit, and risk from similar past incidents | `predict/` is empty |
| Docker, replay | **Not built** | |
| Presentation | Brief written, slides not made | `docs/PRESENTATION.md` |

---

## 3. Setup

Python 3.12 was used (3.11 or newer is required).

```bash
git clone https://github.com/Prashanth-Adibhatla/Bosch-AI-Hackathon.git
cd Bosch-AI-Hackathon
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-agent.txt -e .
```

`requirements-lstm.txt` (PyTorch) is needed only to retrain the old LSTM.

**Gemini key:** create a file `.env` in the repo root with `GEMINI_API_KEY=...`. It is git-ignored. Never commit or print it. Without a key, the same tools run in a fixed order.

**Run:**

```bash
.venv/bin/streamlit run app/dashboard.py
.venv/bin/python -m logpulse.agents.analyst data/samples/demo/7_synthetic_server_cpu_failure.log --limit "cpu above 80"
.venv/bin/python -m logpulse.agents.analyst <log> --ask "Any early warnings if my CPU crashes above 80%?"
.venv/bin/python -m pytest -q
```

Add `--no-llm` to the agent command to run it without Gemini. All 67 tests should pass; they need no data files and no key.

### Files that are NOT on GitHub

Data and models are git-ignored. With GitHub files only, the tests and the web shop and OpenStack demos work, but **BGL logs fail with `FileNotFoundError`**. There are two ways to fix that.

**A. Copy these from a teammate's machine (about 4 MB):**

| File | Used for |
|---|---|
| `models/forest_bgl.joblib` | The detection model (saved with scikit-learn 1.9.1) |
| `models/bgl_masked_messages.parquet` | Matching new BGL lines to known message types |
| `data/processed/bgl_templates.parquet` | The 537 known message types |
| `data/processed/bgl_incident_history.json` | Past incidents |

Then build the vector database. The first run downloads a small embedding model (MiniLM).

```bash
.venv/bin/python -m logpulse.advise.store
```

For training or evaluation, also copy `bgl_events.parquet` (79 MB) and `bgl_labels_EVAL_ONLY.parquet` (6 MB) into `data/processed/`. **Milestone 3 model work needs these two.**

**B. Rebuild everything:** download the raw data (section 4), then run in this order:

```bash
.venv/bin/python -m logpulse.parse.pipeline bgl openstack
.venv/bin/python -m logpulse.eval.train_forest
.venv/bin/python -m logpulse.eval.outcomes
.venv/bin/python -m logpulse.advise.store
```

---

## 4. Datasets

Both come from Loghub, Zenodo record 8196385. Extract `BGL.zip` into `data/raw/bgl/` and `OpenStack.tar.gz` into `data/raw/openstack/`.

| | BGL (main) | OpenStack (second) |
|---|---|---|
| What it is | Blue Gene/L supercomputer | Cloud service (Nova) |
| Lines | 4,747,963, all parsed | 207,820, all parsed |
| Time | 3 Jun 2005 to 4 Jan 2006 | 14 to 17 May 2017 |
| Message types (templates) | 537 | 73 |
| Component used | Midplane, e.g. `R02-M1` | Service: nova-api, nova-compute, nova-scheduler |
| Labels | 348,460 alert lines = 614 failure episodes | 4 faulty virtual machines |
| Metrics | None | Response time, VM start time |
| Used for | Training, testing, incident history | Parsing, checks for services and stuck machines, demo |

**Failure episode:** alert lines across the whole system, where more than 30 minutes of silence starts a new one.

**BGL split, by time:**

| Days | Use |
|---|---|
| 1-90 | Training and tuning of the Random Forest (checked on days 60-90, then trained on all) |
| 30-90 | Tuning of the Day 1 filter and the older models |
| 90+ | Final test, 362 episodes. **Never tune on these.** |

**Facts that matter:**
- FATAL does not mean failure: only 41% of FATAL lines are real alerts.
- The median episode lasts about 30 seconds.
- BGL labels follow message types, which makes known failures easy to recognise.
- OpenStack's faulty VMs log the same messages as healthy ones, only slower. Its abnormal file is the earliest in time, so "train on normal first" is impossible.
- Neither dataset has CPU or memory usage, or a labelled root cause.

### Demo logs in `data/samples/demo/`

| File | Real? | Shows |
|---|---|---|
| `1_warning_before_failure.log` | Real BGL | The time before a failure. Result is Normal: nothing warns here |
| `2_failure_under_way.log` | Real BGL | Failure, Critical |
| `3_normal_operation.log` | Real BGL | Normal hour. The model calls one window Suspicious (a false alarm, not Critical) |
| `4_synthetic_cooling_failure.log` | Made up | Messages BGL never had; new messages at 16:25, model alarm at 16:40 |
| `5_synthetic_normal.log` | Made up | Normal |
| `6_synthetic_server_cpu_rising.log` | Made up | Web shop, CPU rising but still under 80% |
| `7_synthetic_server_cpu_failure.log` | Made up | Same story until web-01 fails |
| `8_openstack_slow_vms.log` | Real OpenStack | 5 stuck virtual machines, 4 of them labelled failures. Suspicious |
| `9_openstack_api_outage.log` | Real OpenStack | Slow responses at 06:25, then nova-api almost stops logging. Critical. Not labelled |

`answers.json` says what really happened in or after logs 1-3, 8 and 9. `data/samples/*_2k.*` are Loghub's small samples, used by the tests.

---

## 5. Data files (created locally, git-ignored)

| File | Content |
|---|---|
| `data/processed/<name>_events.parquet` | One row per log line (columns below) |
| `data/processed/<name>_templates.parquet` | `template_id`, text, count, first and last seen, share of errors |
| `data/processed/<name>_labels_EVAL_ONLY.parquet` | `event_id`, `is_alert`, `alert_type`. Only `eval/` may read it |
| `data/processed/<name>_parse_report.json` | Line counts, time range, levels |
| `data/processed/<name>_evidence_packs.json` | Incidents from the Day 1 batch pipeline |
| `data/processed/bgl_incident_history.json` | 696 past alarms: `incident`, `known_at`, `outcome` (`failing`, `failure_soon`, `none`), `minutes_to_failure` |
| `data/processed/bgl_detector_comparison.csv`, `detection_summary.json` | Day 1 result tables |
| `data/vectordb/` | Chroma database of those 696 incidents |
| `data/scores/*.parquet` | Scores of the four older models |
| `models/forest_bgl.joblib` | **Main model** |
| `models/lstm_bgl.pt`, `fusion_bgl.json` | Older models, comparison only |

**Main columns of `_events.parquet`:** `event_id`, `ts` (UTC), `line_no`, `node`, `node_group` (the component), `service`, `level`, `is_error`, `template_id`, `template`, `params`, `message`, `is_continuation`. OpenStack also fills `request_id`, `instance_id`, `http_status`, `response_time_s`, `operation` and `operation_s`.

---

## 6. How it works

Full diagram: `docs/architecture.png` (drawn by `docs/architecture.py`).

```mermaid
flowchart TD
    A[Log file or pasted text] --> P[Parser: parse/anylog.py]
    P --> B[Toolbox: 13 tools on this log]
    B --> D[Detective, LLM: picks tools]
    D --> G[Safety check: runs detection if it was skipped]
    G --> V[Advisor, LLM: explains and suggests]
    V --> S[Skeptic, code: checks every claim]
    S -- rejected claims, once --> V
    S --> O[Dashboard or terminal]
    Q[User question] --> C[Assistant, LLM: all tools]
    B --> C
    C --> S
```

There are **two separate LangGraph graphs**. Do not mix them up:

| Graph | Input | Purpose |
|---|---|---|
| `agents/analyst.py` | One log, up to 200,000 lines | **The product.** The dashboard uses this. Extend this one |
| `agents/graph.py` | The full parsed dataset | Day 1 batch run with the older filter, no LLM |

---

## 7. Code map

Everything is under `src/logpulse/` unless the path says otherwise.

### Used by the product

| File | What it does |
|---|---|
| `app/dashboard.py` (repo root) | Streamlit pages: Explore the log, Agent analysis, Ask, About. Sidebar: log, limits, Gemini on/off |
| `agents/analyst.py` | The agents, their goals and rules, the graphs, `stream()`, the fixed plan, the command line |
| `agents/tools.py` | `Toolbox` with the 13 tools, and `SPECS`, the descriptions the LLM sees |
| `advise/llm.py` | One Gemini call with forced tool use. Tries several models in turn |
| `advise/checks.py` | The Skeptic, `verify()` |
| `advise/rules.py` | Message type to suggested action |
| `advise/store.py` | Vector database: build, search |
| `advise/risk.py` | Risk from the outcomes of similar incidents |
| `parse/anylog.py` | Reads BGL, OpenStack, JSON lines, CSV and timestamped text; extracts metrics. Returns `Log`. Keeps `request_id`, `instance_id` and `http_status` of OpenStack lines |
| `parse/openstack_known.json` | 72 routine OpenStack messages (in the repo), written by `eval/openstack_known.py` |
| `parse/known.py` | Matches new BGL lines to known templates; unknown ones get IDs N1, N2, ... |
| `parse/bgl.py`, `parse/openstack.py` | Line formats |
| `parse/templates.py` | Template mining with drain3 |
| `detect/forest.py` | Applies the Random Forest, SHAP reasons |
| `detect/threshold.py` | User limits: crossed, first warning, time left |
| `detect/stuck.py` | Operations that started but did not finish in the usual time |
| `detect/service.py` | Traffic drops, slow responses, short spikes |

### Data preparation and evaluation

| File | What it does |
|---|---|
| `parse/pipeline.py` | Raw datasets to Parquet |
| `features/windows.py` | Events to 5-minute windows per component |
| `eval/train_forest.py` | Trains and tests the Random Forest |
| `eval/episodes.py` | Failure episodes from labels |
| `eval/lead_time.py` | `score()`: precision, recall, false alarms, early warning **and the chance rate**. Reuse it for Milestone 3 |
| `eval/outcomes.py` | Writes the incident history |
| `eval/threshold_sim.py` | Simulated test of user limits |
| `eval/openstack_checks.py` | All OpenStack results, with the code the agents use |
| `eval/demo_logs.py`, `eval/synthetic_logs.py` | Create the demo logs |
| `eval/data_profile.py`, `eval/template_accuracy.py`, `eval/compare_table.py` | Numbers for slides |
| `eval/retrieval.py` | Tests the vector-database risk |

### Day 1 and older models, kept for comparison

- `agents/graph.py`, `agents/parser_agent.py`, `agents/detective_agent.py`
- `detect/noise_filter.py`, `zscore.py`, `new_template.py`, `duration.py`, `evidence.py`: the Day 1 filter. `tools.py` also uses `incidents()` from `noise_filter.py`
- `detect/iforest.py`, `deeplog.py` (LSTM), `semantic.py`, `fusion.py`, `features/scores.py`
- `eval/tune.py`, `tune_fusion.py`, `score_file.py`

### Empty, waiting for Milestone 3
`correlate/`, `predict/`

### Tests and other docs
- `tests/test_parse.py`, `test_detect.py`, `test_iforest.py`, `test_models.py`, `test_agents.py` and `test_openstack.py` (the LLM is replaced by a script)
- `docs/REPORT.md`: detailed report of the current version
- `docs/PRESENTATION.md`: demo script, judge questions, what not to claim
- `docs/M1_M2_UPGRADE.md`: the brief behind the OpenStack checks, already built
- `docs/SYSTEM_A_LSTM.md`, `docs/SYSTEM_B_LLM_AGENT.md`: notes on the LSTM, and on Gemini and the vector database

---

## 8. Agents and tools

| Agent | LLM? | Job |
|---|---|---|
| Parser | No | Format, fields, message types, metrics |
| Detective | Yes | Investigates with up to 11 tools, then calls `hand_over` |
| Advisor | Yes | Explains and suggests with 5 tools, then calls `submit_answer` |
| Assistant | Yes | Answers chat questions with all tools that fit the log |
| Skeptic | No | Rejects claims the evidence does not support |

| Tool | What it returns |
|---|---|
| `get_overview` | Format, time range, components, levels, metrics |
| `get_top_messages` | Most frequent message types |
| `detect_anomalies` | Anomalies A1, A2, ... Random Forest for BGL. Other logs: `kind` is `errors`, `traffic_drop`, `slow_responses` or `busy`; level Normal means shown, but no alarm |
| `find_stuck_operations` | Virtual machines that hang while starting: alarm time, limit, time taken (OpenStack only) |
| `find_new_messages` | Message types never seen before |
| `check_limit` | User limit: crossed or not, first warning, minutes left |
| `get_metric_trend` | How a metric developed, per component |
| `explain_anomaly` | SHAP reasons |
| `compare_components` | Components in the order they had problems |
| `search_logs`, `get_lines_around` | Original log lines |
| `find_similar_incidents` | Similar past incidents and what followed (BGL only) |
| `suggest_actions` | Actions from the rules |

**How a run works**
- `Toolbox(read(text, name))` holds one log. `box.run(tool, args)` runs a tool and stores the result as evidence E1, E2, ...
- `stream(box, question, earlier, use_llm)` yields each step, then `{"final": {"level", "findings", "claims", "dropped", "written_by", "off"}}`.
- A claim is `{"kind", "text", "citations"}`. Kinds: `answer`, `what_happened`, `early_warning`, `possible_cause`, `past`, `next_step`.
- Each agent gets at most 7 turns.

**Decided by code, not by the LLM**
- The level: Normal, Suspicious or Critical.
- Limits: the LLM may only check a number the user wrote.
- Detection always runs during an analysis, even if the LLM skips it.
- Numbers, times and most component names in a claim must appear in the cited results.
- A `next_step` must cite `suggest_actions`. An `early_warning` must cite `check_limit`, `find_new_messages` or `find_stuck_operations`.
- The file name is not sent to the LLM, because it can give the answer away.

---

## 9. Detection

**BGL, Random Forest** (400 trees). One row per 5 minutes and midplane: count of each message type, plus all lines, error lines and number of message types. The target is "this midplane logs an alert in this window". The label is never an input. Score 0.5 or more is Critical; 0.25 or more is Suspicious.

**Other logs, statistical checks.** Each component is compared with its own earlier windows in the same log:
- **Errors:** far more error lines than before (median and MAD). More lines without more errors is "busy, but healthy" and raises no alarm.
- **Traffic drop:** under 20% of the usual lines, 3 minutes in a row. Critical, known when the third minute is over.
- **Slow responses:** 95th percentile per minute at least 2 times the usual value, with a robust z-score of at least 8. Suspicious if 2 of 3 minutes are slow or an error falls in the same minute; otherwise a short spike without an alarm. Needs 20 minutes of history.

**Stuck virtual machines (OpenStack).** From "Creating image" to "VM Started". The limit is the larger of 1.25 times the median and the median plus 3 s, from up to 200 earlier finished starts of the same log, at least 10. With fewer it says "not enough history".

**New messages.** BGL: never seen in the history before this log. OpenStack: not in the list of 72 routine messages from a fault-free run. That list is a reference of normal operation, not an earlier history: the run with failures is from 14 May, the fault-free one from 16 May. It also contains the 503 login error, because that run ends with it. Other logs: absent from the first quarter of the log.

**User limits.** Uses only past values. Warns when, twice in a row, the trend would reach the limit within 30 minutes (adjustable), or the value is within 10% of the limit.

**Similar incidents.** Message text is embedded with MiniLM in Chroma. An incident can be used only from `known_at`, one hour after its alarm, so nothing looks into the future.

---

## 10. Results

**Final test: BGL days 90+, 362 failures, run once**

| | Random Forest | Day 1 filter | Alarm on any error |
|---|---|---|---|
| Precision | **0.908** | 0.732 | 0.685 |
| Recall | 0.997 | 0.920 | **1.000** |
| F1 | **0.950** | 0.815 | 0.813 |
| False alarms per day | **0.29** | 0.98 | 1.36 |
| Warned in the hour before | 1.7% | 11.9% | 15.5% |
| Same, by chance | 1.9% | 7.6% | 9.7% |

**Other results**
- User limits, on **simulated** values: false warnings in 0-1% of flat four-hour logs. With little noise it always warned, by a median of 6 to 21 minutes. With strong noise it warned in 31-81% of cases. Not tested on real CPU data.
- Vector-database risk: AUC 0.94 for "already failing", **0.53 (chance) for "failure within the hour"**.
- Day 1 slow-operation detector, not used by the agents: found 4 of 4 faulty VMs with 1 false alarm in 2,069, but the thresholds were set on the same data.
- Older models, days 30-90, F1: Isolation Forest 0.634, semantic 0.626, LSTM 0.520, all combined 0.842, filter alone 0.836.

**OpenStack checks**

Run on all three OpenStack files, about 29.5 hours, each file separately:

| | Run with 4 labelled failures | Normal run 1 | Normal run 2 |
|---|---|---|---|
| Stuck machines | **4 of 4 failures, 1 other alarm** | 0 | 0 |
| Traffic drops | 0 | 0 | 1 (API outage) |
| Slow responses | 0 | 0 | 1 (same outage) |

- The other alarm was for a machine that was also slow (19.8 s, usually about 13 s), but is not labelled a failure.
- For the 4 failures, the alarm came 13 to 34 seconds before the slow start finished. It warns while the problem is happening; it does not predict it.
- Before the outage, all eight pieces of normal run 2 (seven of 2 hours and a shorter last one) are now Normal. With the code before this upgrade, 7 of these 8 were Suspicious.
- **Limits of this test:** 4 failures are few, and we set the limits by hand on this same data. The outage has no label.

---

## 11. Rules for further work

1. Only `eval/` reads the labels. They are never a model input.
2. Split by time, never at random. Do not tune on BGL days 90+.
3. Never quote an early-warning rate or lead time without the chance rate.
4. An alert line is not an early warning. Only signals before the episode count.
5. Template IDs are locked. Re-parsing with other settings changes them and breaks the model and the database.
6. `source_file` is for evidence only: OpenStack file names reveal which file is abnormal.
7. Import `torch`, `chromadb` and `google-genai` inside functions. Tests must pass without them.
8. Numbers come from code. The LLM only chooses tools and writes the text.
9. Every number on a slide must come from a script in the repo.
10. Never commit or print the Gemini key. This repo is public.
11. Out of scope: Grafana or Dynatrace, live production systems, Kubernetes.

---

## 12. Milestone 3: correlate, predict, recommend (proposed plan)

Bosch asks for Correlation and Prediction agents, likely incidents with High / Medium / Low risk, and explainable recommendations. This is a plan, not existing code.

### 12.1 Supervisor agent

An LLM that reads the findings so far and decides which agent works next, or that the work is done. It sees the other agents as tools: `ask_detective`, `ask_correlator`, `ask_predictor`, `ask_advisor`, `finish`.

- A normal log should stop early. A failure should get a deeper investigation, including going back to the Detective with a new question.
- Keep in code: the level, the detection tools that always run, a maximum number of steps, and the Skeptic at the end.
- Without Gemini, the agents run in a fixed order.
- More agents mean more Gemini calls, and the free tier is already often overloaded. Keep the number of calls small.

### 12.2 Correlator agent

Put the logic in `correlate/` and offer it as tools. `compare_components` is the starting point.

| New tool | Result |
|---|---|
| `group_incidents()` | Related alarms joined into one incident, e.g. slow responses, 503 error and traffic drop in log 9 |
| `build_timeline(anomaly_id)` | Key events in order across components: first new message, limit warning, first error, spread, alarm. Include some time before the anomaly |
| `find_origin(anomaly_id)` | Likely first component, with reasons: when it left its own normal level, how many others followed, how quickly |
| `rule_out(anomaly_id)` | Other components that were checked, and why each is unlikely: started later, no change from normal, or a short spike that ended by itself |

- **Test theories:** the agent lists 2 or 3 possible causes and uses tools to try to disprove each one. Show which were supported, which were ruled out, and the evidence.
- Follow one request or virtual machine across services with `request_id` and `instance_id`.
- Judge "left its normal level" against the component's own past, not just by the first error line.
- Say "likely origin", never "root cause". Order in time is not proof.
- On log 7, the origin should be web-01, and web-02 with its single spike should be ruled out. The log was written that way, so this is a check, not a measure of accuracy.
- Accuracy cannot be measured on BGL or OpenStack, because neither labels the root cause. RCAEval (Zenodo 14504480) does. Ask the user before downloading it.

### 12.3 Predictor agent

Put the logic in `predict/`.

| New tool | Result |
|---|---|
| `predict_risk()` | High / Medium / Low with the reasons |
| `forecast_metric(metric)` | Time until a user limit is reached. `check_limit` already calculates this, so reuse it |

1. Start with a clear rule-based risk: level, number of components affected, speed of spread, new messages, minutes until a user limit.
2. Then, if time allows, train one model for "a new failure starts within 60 minutes". Use only windows with no failure under way, so it cannot score by recognising a current failure.
3. Train on days 1-60 and check on days 60-90 with `eval/lead_time.py`. Test once on days 90+.
4. Expect a weak result: three earlier attempts were at or only slightly above chance. If it does not beat chance, say so and do not use it in the product.

### 12.4 Better recommendations

Extend `advise/rules.py` and `suggest_actions`:
- **Rank** the actions, and say how to check that each one worked.
- **Confidence** from evidence: how many independent signals agree, and how close the past matches are.
- **Impact:** components affected, and what may happen if nothing is done.
- **Recovery time** only from data. The incident history does not store episode length yet; `eval/outcomes.py` would have to add it. Episode length shows how long alerts continued, not how long a repair took.

### 12.5 Connect it

New flow: **Supervisor** ⇄ Detective, **Correlator**, **Predictor**, Advisor; then Skeptic and dashboard. Suggested build order: Supervisor with the two existing agents, Correlator, Predictor, better recommendations. Also give the new tools to the Assistant, so the chat can answer "What broke first?".

**Done when**
- Different logs lead to different agent orders, and the dashboard shows each decision with its reason.
- The dashboard shows the timeline, likely origin, ruled-out list and risk with reasons.
- Chat answers "What broke first?" and "How high is the risk?" with evidence.
- It works with `--no-llm`.
- New tests cover each tool, including that nothing uses later data.

---

## 13. Milestone 4: end-to-end demo

**LangGraph Studio** can show the agents deciding. It needs a `langgraph.json`, the LangGraph command line tool and a LangSmith account with its own key. It has not been tried on this project. The graph state holds a `Toolbox` object; for Studio it should hold a simple log ID instead.

1. **Replay:** a time slider that shows only the log up to that moment and runs the code tools again (no LLM, for speed). Log 7 should turn Suspicious before CPU crosses 80%.
2. **Docker:** a `Dockerfile` that runs the dashboard. Pass `GEMINI_API_KEY` when starting the container, never copy `.env` into the image. The git-ignored model and data files must be copied in or mounted. Docker is not installed on the Mac used so far.
3. **Postmortem draft (optional):** text built from the verified claims and the timeline.
4. **Pitch of 5 minutes or less:** update `docs/PRESENTATION.md`, rehearse, and record a backup video in case Gemini or the network fails.

Suggested order if time is short: correlator, rule-based risk, dashboard, replay, pitch. Then Docker, then the prediction model.

---

## 14. How to add a tool

1. Write the logic in its own module, e.g. `correlate/origin.py`.
2. Add a method with the tool's name to `Toolbox` in `agents/tools.py`. Return a small dict of plain values. Raise `ToolError` with a helpful text for wrong input.
3. Add it to `SPECS` (description, parameters, required). The Assistant then gets it automatically.
4. Add its name to the `tools` list of the right agent in `AGENTS` (`agents/analyst.py`), and mention it in that agent's goal.
5. For runs without Gemini, call it in `safety_check()` and turn its result into a claim in `plain_answer()`.
6. If it adds a new kind of claim, extend `KINDS`, add a rule to `verify()` in `advise/checks.py`, and check that the dashboard shows it.
7. If it should affect the level, call `self._find(...)` inside the tool.
8. Add a test to `tests/test_agents.py` with the scripted LLM.

---

## 15. Known limits

- The stuck-machine rule knows only the start of OpenStack virtual machines.
- A traffic drop at the very end of a log, or in a service with under 10 lines a minute, cannot be judged.
- The Random Forest detects failures as they start; it does not predict them. It may miss kinds of failure it never saw.
- The 0.950 F1 is for BGL only.
- The Skeptic checks facts, not logic. A claim that passes can be traced to evidence, but is not proven.
- Action rules were written by hand, not by an expert.
- The Gemini free tier is sometimes overloaded. A run took about 10 to 45 seconds. With Gemini on, tool results, including log lines, are sent to Google.

