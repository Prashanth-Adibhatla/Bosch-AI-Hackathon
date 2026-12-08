# LogPulse: project report

**Bosch Hackathon, 7-8 December 2026. Current version, Milestones 1 and 2.**

**Contents:** 1 Summary · 2 Data · 3 Architecture · 4 Milestone 1 · 5 Milestone 2: detection · 6 Milestone 2: agents · 7 Example · 8 Dashboard · 9 Results · 10 Limits · 11 Technology · 12 Requirements · 13 Next

---

## 1. Summary

LogPulse reads a log, finds problems and early warnings, explains them and suggests what to do. You can add your own limits, such as "my CPU crashes above 80%".

- **LLM agents investigate.** They get a goal and 13 tools, and choose which tools to use.
- **Models and rules detect.** Code calculates the numbers and sets the level: Normal, Suspicious or Critical.
- **Code checks the answer.** Claims with numbers, times or names that are not in the evidence are rejected.

| Main result | |
|---|---|
| Supercomputer logs (BGL), 362 failures on days the model never saw | Precision 0.908, recall 0.997, F1 0.950, 0.29 false alarms a day |
| Cloud logs (OpenStack), about 29.5 hours | 4 of 4 labelled failures, with 1 other alarm. One API outage found |

The model detects failures as they start. It does not predict them.

---

## 2. Data

Both datasets are public and come from Loghub (Zenodo record 8196385).

| | BGL | OpenStack |
|---|---|---|
| What it is | Blue Gene/L supercomputer | Cloud services (Nova) |
| Log lines | 4,747,963 | 207,820 |
| Lines that could not be read | 0 | 0 |
| Time range | 3 Jun 2005 to 4 Jan 2006 | 14 to 17 May 2017 |
| Message types | 537 | 73 |
| Known failures | 348,460 alert lines, grouped into 614 failure episodes | 4 virtual machines |

More than 30 minutes without an alert line starts a new failure episode.

**What we learned from the data**
1. **"FATAL" does not mean failure.** Only 41% of the FATAL lines in BGL are real alerts.
2. **Some errors are normal.** One "Error loading" message appears 46,416 times and is never labelled an alert.
3. **Failures are short.** The median episode lasts about 30 seconds.
4. **Failing virtual machines write the same messages as healthy ones.** They are only slower, so we have to measure time, not count messages.

---

## 3. Architecture

![LogPulse architecture](architecture.png)

---

## 4. Milestone 1: understand the logs

The **Parser** is code, not an LLM. An LLM would be too slow for millions of lines and could invent values.

1. **Detect the format:** BGL, OpenStack, JSON lines, CSV, or text with timestamps.
2. **Extract the fields:** time, component, level, message. For OpenStack also request ID, virtual machine ID, HTTP status and response time.
3. **Group the messages:** Drain3 replaces changing parts with `<*>`. `Took 19.84 seconds to build instance.` becomes `Took <*> seconds to build instance.`
4. **Find metrics:** values such as `cpu=72%` or `response_time=310ms` become time series.
5. **Keep the labels apart:** the answers are stored in separate files that only the training and evaluation code reads.

On Loghub's hand-checked samples of 2,000 lines, 98.8% (BGL) and 100% (OpenStack) of the lines were grouped correctly.

---

## 5. Milestone 2: how problems are detected

| Check | Logs | How it works |
|---|---|---|
| **Random Forest** | BGL | Counts each message type per 5 minutes and hardware group (midplane), and returns a failure score. 0.5 or more is Critical, 0.25 or more is Suspicious. SHAP shows which messages raised the score |
| **Error spike** | Others | Far more error lines than this component had before |
| **Traffic drop** | Others | Under 20% of the usual lines, 3 minutes in a row |
| **Slow responses** | Others | At least twice the usual response time and far outside its normal variation |
| **Stuck virtual machine** | OpenStack | The machine has not started when the usual time, about 13 s, is clearly over. The alarm comes while it is still stuck |
| **New messages** | All | Message types that are not known from before |
| **Your own limit** | All with metrics | Warns if the trend would cross your limit within 30 minutes, or if the value is within 10% of it |

**Normal spike or real problem?** One slow minute without an error is a "short spike". More lines without more errors is "busy, but healthy". Both are shown, but neither raises the level.

**Nothing looks ahead.** The BGL model was trained on days 1-90 and tested on later days. The traffic, response, stuck-machine and limit checks use only earlier values from the same log.

---

## 6. Milestone 2: the agents

**Agent:** an LLM with a goal and tools. It picks a tool, reads the result and decides what to do next.
**Tool:** a normal function the LLM can call, for example `check_limit(metric, limit)`.

| Agent | LLM? | Job |
|---|---|---|
| **Parser** | No | Reads the log |
| **Detective** | Yes | Chooses tools, finds problems and investigates them |
| **Advisor** | Yes | Explains what happened and suggests next steps |
| **Assistant** | Yes | Answers questions in the chat |
| **Skeptic** | No | Rejects claims the evidence does not support |

The LLM is Google Gemini. LangGraph connects the agents. The Detective always works before the Advisor; inside its turn, each agent decides freely which tools to use.

### The 13 tools

| Group | Tool | What it does |
|---|---|---|
| Look | `get_overview` | Format, time range, components, metrics |
| | `get_top_messages` | Most frequent messages |
| | `search_logs` | Finds lines by word, level, component, time, request or machine ID |
| | `get_lines_around` | Lines before and after a given line |
| Detect | `detect_anomalies` | Random Forest for BGL; error spikes, traffic drops and slow responses for other logs |
| | `find_new_messages` | Messages not known from before |
| | `find_stuck_operations` | Virtual machines that hang while starting (OpenStack only) |
| | `check_limit` | Your limit: crossed or not, first warning, time left |
| | `get_metric_trend` | How a metric developed |
| Investigate | `explain_anomaly` | Why it was flagged (SHAP for BGL) |
| | `compare_components` | Which component had problems first |
| Advise | `find_similar_incidents` | Searches 696 past incidents in ChromaDB (BGL only) |
| | `suggest_actions` | Next steps from hand-written rules |

### What keeps the agents honest
- The LLM cannot set the level.
- It can only check a limit the user wrote. It cannot invent one.
- If the Detective skips detection, code runs it.
- Every claim must name its evidence. The Skeptic checks the numbers, times and most component names, and sends bad claims back once.
- The LLM never sees the file name, because a name like "slow_vms" gives away the answer.
- If Gemini is unavailable, the same tools run in a fixed order, and the page says so.

---

## 7. Example: a real API outage

This is a real run with Gemini on an hour of OpenStack logs (demo log 9). It made 13 tool calls, including the overview that starts every run.

1. The Detective runs the detection tools. They find slow responses at 06:25 and a traffic drop from 06:26.
2. It asks for the most frequent errors, then reads the lines around one of them, a 503 error while checking a login token.
3. It looks for the last lines of nova-api, then hands over.
4. The Advisor asks for suggested actions.
5. The Skeptic accepts 4 of 4 claims.

**Result: Critical**
- Log lines from nova-api almost stopped at 06:26.
- Just before, responses took 2,240 ms. Usually they take about 376 ms.
- **Possible cause:** a 503 error from the identity server at 06:25:03.
- **Next step:** check the identity service (Keystone) and the network path to it.

The dataset has no label for this outage, so the cause is not confirmed.

---

## 8. Dashboard

| Page | Content |
|---|---|
| **Explore the log** | Line counts, service health, log volume, metrics, message types, table with filters |
| **Agent analysis** | Every tool call with its reason, level, claims with evidence, charts, anomalies |
| **Ask** | Chat with the Assistant |
| **About** | The tools and the test results |

You can choose a demo log, upload a file or paste lines. There are 9 numbered demo logs, 5 real and 4 made up, plus a small OpenStack sample. The page says which logs are made up.

---

## 9. Results

### BGL: days after day 90, 362 failures, tested once

| | Random Forest | Alarm on any error |
|---|---|---|
| Precision | **0.908** | 0.685 |
| Recall | 0.997 | **1.000** |
| F1 | **0.950** | 0.813 |
| False alarms per day | **0.29** | 1.36 |

**Early warning:** the model warned in the hour before 1.7% of failures. By chance it would be 1.9%, so it gives no early warning.

### OpenStack: three files, about 29.5 hours

| | Run with 4 labelled failures | Normal run 1 | Normal run 2 |
|---|---|---|---|
| Stuck machines | **4 of 4 failures, 1 other alarm** | 0 | 0 |
| Traffic drops | 0 | 0 | 1 (API outage) |
| Slow responses | 0 | 0 | 1 (same outage) |

- The other alarm was for a machine that was also slow, but is not labelled a failure.
- For the 4 failures, the alarm came 13 to 34 seconds before the slow start finished.
- Four failures are few, and the limits were set by hand on this same data. This is not an independent test.

### Your own limits: simulated values only

| Situation | Result |
|---|---|
| No real trend | False warning in 0-1% of four-hour logs |
| Rising, little noise | Always warned before the limit, by a median of 6 to 21 minutes |
| Rising, strong noise | Warned in 31-81% of cases |

### Software
67 automated tests pass. They need no downloaded datasets, models or API key.

### How to reproduce the numbers

| Numbers | Command |
|---|---|
| Data | `python -m logpulse.eval.data_profile` |
| Message grouping | `python -m logpulse.eval.template_accuracy` |
| Random Forest | `python -m logpulse.eval.train_forest --final` (never tune on this test) |
| Alarm on any error | `python -m logpulse.eval.compare_table` |
| OpenStack | `python -m logpulse.eval.openstack_checks` |
| Your own limits | `python -m logpulse.eval.threshold_sim` |

---

## 10. Limits

- **Detection, not prediction.** The Random Forest recognises failures as they start, and may miss kinds it has never seen.
- **F1 0.950 is for BGL only.** Its labels follow message types, which makes known failures easier to recognise than on a new system.
- **No test on real CPU data.** The CPU demo logs are made up.
- **The Skeptic checks facts, not logic.** A claim that passes can be traced to evidence, but is not proven.
- **No proven root causes.** The system shows what happened first, which is a hint.
- **Action rules are hand-written**, not by an operations expert.
- **Gemini's free tier is sometimes overloaded.** Runs took about 10 to 45 seconds. Tool results, including log lines, are sent to Google.

---

## 11. Technology

| Part | Used |
|---|---|
| Language | Python 3.12 |
| Parsing and storage | pandas, Drain3, Parquet |
| Detection | scikit-learn (Random Forest), SHAP, statistical rules |
| Agents | LangGraph, Google Gemini |
| Past incidents | ChromaDB with MiniLM embeddings |
| Dashboard | Streamlit, Plotly |
| Tests | pytest |

---

## 12. Bosch requirements

| Requirement | Status |
|---|---|
| Load, parse and explore logs | Done |
| Key events, metrics and trends | Done |
| Detect anomalies and error spikes, with evidence | Done |
| Early-warning signals | Done: own limits, new messages, stuck machines |
| Tell normal spikes from real problems | Done |
| Log Analysis Agent | Done |
| Questions in plain language | Done |
| Recommended actions | Basic |
| Correlate events across services | Milestone 3 |
| Predict incidents, with High, Medium or Low risk | Milestone 3 |
| Replay, Docker, final presentation | Milestone 4 |

---

## 13. Next

1. **Supervisor:** an LLM that decides which agent works next
2. **Correlator:** joins related alarms into one incident, shows the timeline and what likely broke first, and tests possible causes
3. **Predictor:** risk level with reasons, and the time left before a limit
4. **Better advice:** ranked actions with confidence and impact
5. **Demo:** replay of a log, Docker, presentation

This is a plan and may change. Setup and code details are in [CLAUDE.md](../CLAUDE.md).
