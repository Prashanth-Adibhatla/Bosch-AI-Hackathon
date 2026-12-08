# LogPulse: presentation brief (Day 2)

**One line:** Give LogPulse a log and your own limits. Its agents choose their tools, look for problems and early warnings, and prove every statement with log evidence.

**Contents:** 1 What changed · 2 Data · 3 Agents and tools · 4 Detection model · 5 Your own limits · 6 Results · 7 Demo · 8 Judge questions · 9 What not to claim · 10 Next

---

## 1. What changed after the judges' feedback

| Feedback | Change |
|---|---|
| "It is not really an agent" | The LLM now gets a goal and 13 tools, and decides itself which to call and when to stop |
| Four models in a hybrid | One strong model, a Random Forest. The four older models stay in the repo as a comparison |
| "Let me give my own threshold" | Say "my CPU crashes above 80%" in the chat, or enter it in the sidebar. LogPulse looks for early warnings against that limit |
| Only BGL logs | Also reads OpenStack, JSON lines, CSV and text logs with timestamps |
| OpenStack problems were missed | New checks: stuck virtual machines, log lines that almost stop, slow responses. Short spikes no longer raise an alarm |

---

## 2. Data

| | BGL (main dataset) | OpenStack (second dataset) |
|---|---|---|
| What it is | Blue Gene/L supercomputer logs | Cloud (Nova) service logs |
| Log lines | 4,747,963 | 207,820 |
| Time range | 3 Jun 2005 to 4 Jan 2006 | 14 to 17 May 2017 |
| Lines that failed to parse | 0 | 0 |
| Message types (templates) | 537 | 73 |
| Known failures | 348,460 alert lines = 614 failure episodes | 4 faulty virtual machines |

**Failure episode:** alert lines close together in time. More than 30 minutes of silence starts a new episode.

**Why BGL is the main dataset:** 4 failures in OpenStack are too few to train or test a model.

### Patterns we found
1. **"FATAL" does not mean failure.** Of 855,501 FATAL lines, 348,398 (41%) are real alerts.
2. **Some errors are noisy but normal.** Example: `ciod: Error loading ... No such file or directory` appears 46,416 times and is never labelled an alert. The text points to a missing program file.
3. **Failures are short.** The median episode lasts 27 seconds, so a rule that waits for a long problem misses most of them.
4. **OpenStack's faulty machines log the same messages as healthy ones; they are just slower.** They took 29 to 51 s to start. Healthy ones took 10 to 27 s.

---

## 3. Agents and tools

**Agent:** an LLM with a goal and tools. It picks a tool, reads the result, and decides the next step.
**Tool:** a normal function with a name and a description, for example `check_limit(metric, limit)`. The numbers come from the tool, never from the LLM.

```mermaid
flowchart TD
    A[Log in almost any format] --> P[Parser Agent]
    U[Your limits] --> D
    P --> D[Detective Agent<br/>LLM]
    D <--> T1[Detection and<br/>investigation tools]
    D --> G[Safety check<br/>runs detection if it was skipped]
    G --> V[Advisor Agent<br/>LLM]
    V <--> T2[Past incidents, actions,<br/>explanation tools]
    V --> S[Skeptic<br/>code checks every claim]
    S -- rejected claims, once --> V
    S --> O[Dashboard]
    Q[Your question] --> C[Assistant Agent<br/>LLM, all tools]
    C --> S
```

| Agent | Job | LLM? |
|---|---|---|
| Parser | Finds the format, fields, message types and metrics | No |
| Detective | Investigates the log with up to 11 tools | Yes |
| Advisor | Explains, compares with past incidents, suggests the next step | Yes |
| Assistant | Answers questions in the chat with all tools that fit the log | Yes |
| Skeptic | Rejects claims that the evidence does not support | No |

| Tool | What it does |
|---|---|
| `get_overview` | Format, time range, components, metrics |
| `get_top_messages` | Most frequent message types |
| `detect_anomalies` | Random Forest for BGL. Other logs: more errors than usual, log lines that almost stop, slow responses |
| `find_stuck_operations` | Virtual machines that hang while starting (OpenStack only) |
| `find_new_messages` | Messages never seen before |
| `check_limit` | Your own limit: crossed or not, first warning, time left |
| `get_metric_trend` | How CPU, memory or response time developed |
| `explain_anomaly` | SHAP: which messages raised the score |
| `compare_components` | Which component had problems first |
| `search_logs`, `get_lines_around` | Read the original lines |
| `find_similar_incidents` | Vector database of 696 past BGL incidents |
| `suggest_actions` | Next steps from hand-written rules |

**What the LLM may not do** (enforced by code): set Normal / Suspicious / Critical, invent a limit, skip detection, or state a number that is not in a tool result.

If Gemini is unavailable, the same tools run in a fixed order, and the page says so.

---

## 4. Detection model: Random Forest

- Input: how often each message type appeared in 5 minutes on one midplane, plus totals.
- It learned from labelled failures on days 1-90. The label is the training answer, never an input.
- Output: a failure score. 0.5 or more is Critical, 0.25 or more is Suspicious.
- SHAP shows which messages raised the score.

**Limit of this model:** BGL labels follow message types, so it recognises kinds of failure it has met. New kinds are the job of `find_new_messages`.

---

## 5. Your own limits

`check_limit` goes through the values in time order and only uses the past. It warns when, twice in a row:
- the recent trend is clearly towards the limit and would reach it within 30 minutes (you can change this), or
- the value is within 10% of the limit.

A single short spike below the limit gives no warning.

---

### Checks for logs without a trained model
- **Stuck machine:** a virtual machine usually starts in about 13 s. If it takes over 1.25 times the usual time (and at least 3 s longer), the alarm comes while it is still stuck.
- **Traffic drop:** a service writes less than 20% of its usual lines for 3 minutes in a row.
- **Slow responses:** at least twice the usual response time, and far outside its normal variation. One slow minute without an error is a short spike and raises no alarm.
- **More lines without more errors:** "busy, but healthy", no alarm.

Each check compares a service only with its own past in the same log.

---

## 6. Results

### Final test: days 90+, 362 failures, run once

| | Random Forest | Our Day 1 filter | Alarm on any error |
|---|---|---|---|
| Precision | **0.908** | 0.732 | 0.69 |
| Recall | 0.997 | 0.920 | **1.00** |
| F1 | **0.950** | 0.815 | 0.813 |
| False alarms per day | **0.29** | 0.98 | 1.36 |

### Early warning
- The Random Forest detects failures as they start. It does not warn earlier than chance (1.7% against 1.9%).
- The Day 1 filter warned in the hour before 11.9% of failures, against 7.6% by chance (p = 0.002), median 32 minutes. It is not part of the new agents.
- Limit check, on **simulated** values: with no real trend, 0-1% of four-hour logs gave a false warning. With little noise it always warned before the limit, by a median of 6 to 21 minutes depending on how fast the value rose. With strong noise it warned in 31-81% of cases. It has not been tested on real CPU data.

### OpenStack checks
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

### The four older models (days 30-90, tuning period, not comparable with the final test)
Isolation Forest F1 0.634, semantic 0.626, LSTM 0.520, all four combined 0.842, filter alone 0.836. Combining them gained almost nothing, so we replaced them.

---

## 7. Demo (about 3 minutes)

Start: `.venv/bin/streamlit run app/dashboard.py`. Run each step once before presenting. Gemini takes about 10 to 40 seconds.

1. **Explore the log**, example "Web shop: CPU is rising". *"The Parser found the format, the services and the CPU values by itself."*
2. **Ask**, click "My CPU will crash if it goes beyond 80%...". *"The limit is mine, not the system's. It warned at 10:35, at 60%. The spike on web-02 is ignored, because it was one short peak."*
3. Choose "Supercomputer: unseen cooling failure", **Agent analysis**, **Run the agents**. *"Watch it choose its tools. New messages gave the first sign at 16:25, the model raised the alarm at 16:40."*
4. Open **Evidence**. *"Every claim points to a tool result, and code checks the numbers."*

Say that both logs are made up.

**Real data instead:** "OpenStack cloud: API outage". *"Responses became six times slower at 06:25. Then the API almost stopped logging. The agent noticed both."* Or "OpenStack cloud: virtual machines get stuck", then open **Show what really happened** to compare with the labels.

---

## 8. Likely judge questions

**Why is this an agent now?** The LLM decides which tools to call. Different logs lead to different tool calls, and the page shows each one with its reason.

**Why not let the LLM detect the anomalies?** It is slow on millions of lines and can make things up. The model detects; the agent investigates and explains.

**What if the agent forgets to run detection?** A safety check in code runs it.

**How do you stop it from making things up?** The Skeptic checks every number, time and component name against the cited results and sends bad claims back once. It cannot check logic, so a claim that passes is traceable, not proven.

**Is 0.95 real or overfitted?** It was trained on days 1-90 and tested once on later days. The caveat: BGL's failures repeat known message types, which makes this dataset easier than a new system would be.

**Does it work on my logs?** It reads most logs with timestamps. Limits, new messages and the statistical check work there. The trained model and the incident database are for BGL only.

**How do you tell a normal spike from a real problem?** A problem must last, or come with errors. In the web shop demo, web-02 has one slow minute and gets no alarm; web-01 stays slow and does.

**Why no machine learning for OpenStack?** There are only 4 labelled failures. A model would learn those 4, and the score would mean little.

**Why Python and not Spring with LangChain4j?** Our models, SHAP, parser and vector database are Python, and LangGraph is the framework named in the task. A Java service could call this through an API later.

---

## 9. What not to claim
- "We predict failures." The limit check warns about a trend; the model detects.
- "95% on any log." That number is for BGL only.
- "32 minutes of warning" from the web shop demo as a result. That log is made up.
- "100% on OpenStack." Say "4 of 4 labelled failures, with 1 other alarm".
- "The API was down." The log only shows that its lines almost stopped.
- "The AI finds the root cause." `compare_components` shows who was first, which is a hint, not proof.

---

## 10. Next
1. Correlator: timeline, what broke first, what was ruled out
2. Predictor: risk and time to failure, always compared with chance
3. Replay of a past log, Docker, rehearsal

---

## Where the numbers come from
| Numbers | Command |
|---|---|
| Data and patterns | `python -m logpulse.eval.data_profile` |
| Random Forest | `python -m logpulse.eval.train_forest` (the final test was run once; do not tune on it) |
| Day 1 filter, alarm on any error | `python -m logpulse.eval.compare_table` |
| OpenStack checks | `python -m logpulse.eval.openstack_checks` |
| Limit check, simulated | `python -m logpulse.eval.threshold_sim` |
| Older models | `python -m logpulse.eval.score_file data/scores/iforest_bgl.parquet`, `python -m logpulse.eval.tune_fusion` |
