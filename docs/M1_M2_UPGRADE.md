# Milestone 1 and 2 upgrade: best parts of the two teammate repos

**Task:** improve our finished Milestones 1 and 2 with the changes below. **Do not start Milestone 3 or 4.**

**Status, 8 Dec: all 10 changes are built.** Logs 8 and 9 were also checked with Gemini. Section 1 describes the state before the upgrade.

**Sources**
- **F** = https://github.com/felix-xz/logpulse_openstack
- **K** = https://github.com/karrthiknamasani-bot/LogPulse-Bosch-AI-Hackathon

Our repo stays the base. Re-implement the ideas in our structure instead of copying files. Read `docs/IMPLEMENTATION.md` first if you don't know the code.

---

## 1. Why

Our BGL detection is good and **must not change**. OpenStack is the weak spot. I ran our current tools (`--no-llm`) on real OpenStack logs:

| Real log | What our agent does today |
|---|---|
| Abnormal run, 14 May 20:30-22:00, 4 labelled failed VMs | `detect_anomalies` finds **nothing**. It finds the slow VMs only if the user sets a limit on spawn time |
| API outage, 17 May 06:25 | Reports the new error, but **not** that responses took 4 s or that API traffic then almost stopped |
| Eight 2-hour pieces of the normal2 run, before the outage | **5 of 8 are called Suspicious**, because routine warnings look "new" |

Causes:
- `Toolbox._statistics()` only looks for **more** lines or errors. It ignores slow responses, slow VMs and traffic that stops.
- `find_new_messages` calls a message new if it is absent from the first quarter of the log, so any rare routine message counts.
- `detect/duration.py` from Day 1 can find the slow VMs, but the agents never call it.

---

## 2. Changes, in order

| # | Change | From | Milestone | Priority |
|---|---|---|---|---|
| 1 | Keep request ID, VM ID and HTTP status when reading OpenStack logs | F, K | 1 | Must |
| 2 | New tool `find_stuck_operations` | F | 2 | Must |
| 3 | Traffic-drop check | F | 2 | Must |
| 4 | Slow-response check | F | 2 | Must |
| 5 | Tell a harmless spike from a real problem | F | 2 | Must |
| 6 | List of routine OpenStack messages | Ours | 2 | Must |
| 7 | Two real OpenStack demo logs | - | 2 | Must |
| 8 | Explore page: service health, line counts, filters | F, K | 1 | Should |
| 9 | Metric chart with usual value and markers | F | 2 | Should |
| 10 | Three more action rules | F | 2 | Should |

### Change 1: keep the IDs
`parse/openstack.py` already extracts `request_id`, `instance_id` and `http_status`, but `read_openstack()` in `parse/anylog.py` drops them.
- Add the three columns to its events. Other formats get empty values, so every `Log.events` has the same columns.
- Let `search_logs` also match `request_id` and `instance_id`.

### Change 2: `find_stuck_operations` (the most valuable change)
A healthy VM goes from "Creating image" to "VM Started" in about 13 s. If "VM Started" has not appeared in time, raise the alarm **while the VM is still stuck**.

- Limit = the larger of `median x 1.25` and `median + 3 s`, from up to 200 **earlier finished** VMs of the same log. At least 10 are needed. If there are fewer, return "not enough history", not "no problem".
- F learned a fixed limit (16.3 s) from the normal files. Learning from the log itself gives the same alarms and needs no training file.
- VMs that never start also count, once their limit has passed before the log ends.
- Put the rule in a new file, `detect/stuck.py`. Offer the tool only for OpenStack logs, as `find_similar_incidents` is offered only for BGL.
- Return: VM ID, start time, alarm time, limit, time taken (or "not finished"), seconds between the alarm and the "seconds to spawn" line, and an example `line_no`.
- Level: Suspicious. Call `self._find(...)`.

### Changes 3 and 4: traffic drop and slow responses
Add both to `detect_anomalies` for non-BGL logs, beside `_statistics()`, so they get IDs (A1, A2, ...) and always run. Put the rules in a new file, `detect/service.py`.

**Traffic drop**, per component, in 1-minute windows:
- fewer than 20% of the usual lines, 3 minutes in a row
- usual = median of up to 30 earlier windows, ending before those 3 minutes; at least 10 windows, and at least 10 lines a minute
- leave out the incomplete first and last minute of the log
- Level: Critical. Wording: "log lines from nova-api almost stopped". Do not say "the service is down"; the log cannot prove that.

**Slow responses**, on `response_time_ms` per component, in 1-minute windows:
- value = 95th percentile, for minutes with at least 5 requests (at least 1 if the log has only one value a minute)
- usual = median of up to 60 earlier minutes, at least 10
- flagged if the value is at least 2 times the usual **and** the robust z-score is at least 8 (scale: the larger of 1.4826 x MAD and 5% of the median)

Do not treat every non-2xx status as an error, as F does: OpenStack returned about 4,000 routine 404 responses, but only two 503s. Count **5xx only**.

`_anomaly()` builds its result from errors and line counts. Add a `kind` field (`errors`, `traffic_drop`, `slow_responses`, `busy`), and make sure `explain_anomaly` and the dashboard work for each kind. A traffic drop may have no log lines inside its window.

### Change 5: harmless spike or real problem
Bosch lists "telling normal spikes apart from real anomalies" as a scenario.
- **Slow responses:** real (Suspicious) if at least 2 of 3 consecutive minutes are flagged, or if an error line falls in the same minute. Otherwise it is a "short spike".
- **More log lines only**, with no extra errors and no slow responses: "busy, but healthy".
- Show both in the results, but do not let them raise the level. Today, extra log lines alone raise it to Suspicious.

### Change 6: routine OpenStack messages
- Build a list of masked messages (`mask()` in `parse/templates.py`) from `openstack_normal1.log`. It has 72 entries.
- Save it as a small file **inside the repo**, for example `src/logpulse/parse/openstack_known.json`, with the script that creates it. `models/` and `data/processed/` are git-ignored.
- For OpenStack logs, `find_new_messages` calls a message new only if it is not in this list. Update `meaning_of_new` to say so.
- The 503 login errors are also in this list, because normal1 ends with the same error. The outage must therefore be found by changes 3 and 4.
- This list is a reference of normal operation, not a time-ordered history: the abnormal run is from 14 May, normal1 from 16 May. Say so in the docs.

### Change 7: two real demo logs
Cut them in `eval/demo_logs.py`, by each line's own timestamp, and add them to `CASES` in the dashboard:

| File | Source | Time (2017) | Lines |
|---|---|---|---|
| `8_openstack_slow_vms.log` | `openstack_abnormal.log` | 14 May 20:30 to 22:00 | 11,615 |
| `9_openstack_api_outage.log` | `openstack_normal2.log` | 17 May 05:45 to 06:45 | 6,241 |

Add both to `answers.json`. Only log 8 has labels; the outage is **not labelled**. Cut by the timestamp field, not with `grep` on the date: the first column also contains a date.

### Change 8: Explore page
- **Service health table** (F): per component, lines, errors, error rate, 95th percentile response time, 5xx count.
- **Line counts** (K): total, read, traceback lines merged, blank, not readable. They must add up to the total.
- **Filters on the structured table** (K): text, level, component, VM ID and request ID. Filter first, then limit to 500 rows.
- **Gaps** (K): do not draw a line across a period without data.

### Change 9: metric chart
On the Agent analysis page, show the slow-response metric with its usual value as a dotted line. Mark real problems and short spikes with different symbols, not only different colours.

### Change 10: action rules
Add to `advise/rules.py`, before the general "Access problem" rule, which would otherwise catch some of these:

| Problem | Suggested check |
|---|---|
| VM start is stuck | Check the compute host: hypervisor, disk speed and image storage. Rebuild or move the VM if it does not start |
| Log lines from a service almost stopped | Check that the service is running and reachable, then the services it depends on |
| Token or identity server error | Check the identity service (Keystone) and the network path to it |

Make `suggest_actions` use the new results. Leave F's recovery times out: they are estimates, not measured.

---

## 3. Connecting it to the agents

1. `SPECS` in `agents/tools.py`: add `find_stuck_operations`. The description should say that it warns while an operation is still stuck. Extend the description of `detect_anomalies`.
2. `AGENTS` in `agents/analyst.py`: add the tool to the Detective and mention it in the goal. The Assistant gets all tools from `SPECS`.
3. `tools_for()`: offer it only for OpenStack logs.
4. `safety_check()`: run it for OpenStack logs if the Detective skipped it. `Toolbox.analysed` should require it there too.
5. `plain_answer()`: turn its result into a claim, so it works without Gemini.
6. `advise/checks.py`: an `early_warning` claim may now also cite `find_stuck_operations`. Update the rule text in `RULES` to match.

---

## 4. Tested prototype

These functions gave the numbers in section 5. Tidy them up for the repo.

```python
import numpy as np
import pandas as pd


def stuck(start, end, log_end, min_hist=10, hist=200, ratio=1.25, extra=3.0):
    """start, end: Series of VM ID -> time. Uses only VMs that finished before this one started."""
    d = pd.DataFrame({"s": start, "e": end.reindex(start.index)})
    d["took"] = (d.e - d.s).dt.total_seconds()
    out = []
    for i, s in start.sort_values().items():
        past = d[d.e < s].sort_values("e").took.tail(hist)
        if len(past) < min_hist:
            continue
        limit = max(past.median() * ratio, past.median() + extra)
        alarm = s + pd.Timedelta(seconds=limit)
        if alarm <= log_end and (pd.isna(d.e[i]) or d.e[i] > alarm):
            out.append({"id": i, "start": s, "alarm": alarm, "limit": limit, "took": d.took[i]})
    return out


def drops(ts, t0, t1, step="1min", hist=30, min_hist=10, floor=10, share=0.2):
    """ts: times of one component's lines. Returns the third low minute of each drop."""
    grid = pd.date_range(t0.ceil(step), t1.floor(step), freq=step)[:-1]
    c = ts.dt.floor(step).value_counts().reindex(grid, fill_value=0).sort_index()
    usual = c.shift(3).rolling(hist, min_periods=min_hist).median()
    low = (c < share * usual) & (c.shift(1) < share * usual) & (c.shift(2) < share * usual) & (usual >= floor)
    return [(t, usual[t], c[t]) for t in c.index[low & ~low.shift(1, fill_value=False)]]


def spikes(values, step="1min", hist=60, min_hist=10, z=8, ratio=2.0, min_count=5):
    """values: response times indexed by time, sorted."""
    r = values.resample(step)
    v = r.quantile(0.95)[r.size() >= min_count]
    usual = v.shift().rolling(hist, min_periods=min_hist).median()
    mad = (v - usual).abs().shift().rolling(hist, min_periods=min_hist).median()
    score = (v - usual) / np.maximum(1.4826 * mad, 0.05 * usual)
    return [(t, v[t], usual[t]) for t in v.index[(score >= z) & (v >= ratio * usual)]]
```

`start` is the first line per VM containing "Creating image", `end` the first containing "VM Started".

---

## 5. Expected results

**All OpenStack data (about 29.5 hours, 3 files, each run separately)**

| Check | Abnormal (2.3 h) | normal1 (6.4 h) | normal2 (20.8 h) |
|---|---|---|---|
| Stuck VMs | 5 alarms: 4 of 4 labelled failures, 1 other | 0 | 0 |
| Traffic drop | 0 | 0 | 1, the outage |
| Slow responses | 0 | 0 | 1, the outage |

With the list from change 6, none of the eight normal2 pieces has a new warning or error (5 of 8 today).

**Log 8, slow VMs.** The median limit is 16.4 s.

| VM | Creating image | Alarm | Start took | Spawn finished | Labelled failure |
|---|---|---|---|---|---|
| `544fd51c` | 21:07:37 | 21:07:54 | 34.6 s | 21:08:19 | Yes |
| `ae651dff` | 21:08:41 | 21:08:57 | 22.4 s | 21:09:11 | Yes |
| `a445709b` | 21:42:43 | 21:42:59 | 44.5 s | 21:43:33 | Yes |
| `d7d68893` | 21:44:37 | 21:44:54 | 19.8 s | 21:45:04 | No, but really slow |
| `1643649d` | 21:46:49 | 21:47:05 | 25.2 s | 21:47:20 | Yes |

**Log 9, API outage**
- 06:25: 95th percentile response time 2,240 ms, usually 376 ms. The slowest request took 4,164 ms.
- 06:25:03: ERROR "Bad response code while validating token: 503" on nova-api.
- 06:26 to 06:28: no nova-api lines, usually about 70 a minute. The drop is known at 06:29. nova-compute keeps logging.
- Expected level: Critical.

**Web shop logs 6 and 7**
- web-02 at 09:40: one short response-time spike (343 ms, usually 120). It must **not** raise the level.
- web-01: first real slow-response warning at 10:50.
- No traffic drops.
- The CPU limit results must stay the same: first warning 10:35, limit crossed 11:07 in log 7.

---

## 6. How to describe these results honestly

- Only **4 labelled failures**. Say "4 of 4, with 1 other alarm", never "100% accurate".
- The stuck-VM alarm came **13 to 34 seconds** before the slow start finished for the 4 failures. It warns while the problem is happening. It does not predict it.
- I chose the thresholds by hand while looking at this same data, so this is not an independent test. The stuck-VM result was the same with a ratio of 1.2, 1.25 and 1.5.
- The outage has no label. normal1 also ends with the same 503 error at 06:25 the day before, so a daily scheduled job is possible. That is a guess, not a finding.
- The BGL result (F1 0.950) does not change and must not be mixed with these numbers.

---

## 7. What not to take

| Idea | Why not |
|---|---|
| Wrong-order check (K) | Tested on our data, learned from normal1: it found **0 of 4** failures and flagged 7 of 1,512 VMs. It works on K's Kalaki data, which has no timestamps, so our parser and time-based checks cannot use it |
| K's five-detector hybrid | Same result as its wrong-order check alone. The judges also asked for one model |
| F's Random Forest for OpenStack | F1 1.00, but from 4 failures, with only 1 in its test set |
| F's Isolation Forest | 2 false alarms in the abnormal run and 21 over all VMs. The stuck-VM rule has 1 |
| K's LogHub scores | They count all 198 VMs in the abnormal file as failures; only 4 are labelled |
| Fixed error-rate or latency limits (F) | Limits come from the user or from the log's own history |

**Leave for Milestones 3 and 4:** incident grouping, request tracing and root cause (F), risk table and playbook (F), replay (K), Docker (F). Change 1 prepares the IDs they need.

---

## 8. Rules

- Do not retrain or tune the Random Forest, change template IDs or re-parse the datasets.
- Only `eval/` reads labels. File names containing normal or abnormal must never reach a detector.
- Every check uses only earlier data.
- Tests must pass without Gemini, chromadb, torch or the git-ignored files.
- No LLM sets a level, a limit or a number.

---

## 9. Done when

1. All existing tests pass (47 today).
2. New tests cover: a stuck VM and one that never starts; too little history; a traffic drop, and none at the end of a log; a real slow period against a one-minute spike; extra lines without errors staying Normal; routine OpenStack messages not called new; IDs kept and searchable; and that adding later lines does not change earlier alarms.
3. Logs 8 and 9 give the results in section 5 with `--no-llm`, and once with Gemini.
4. The results for demo logs 1-5 are unchanged.
5. A new script, `eval/openstack_checks.py`, prints the table in section 5, so every number can be reproduced.
6. The dashboard pages are checked in the browser with logs 2, 6, 8 and 9.
7. `docs/PRESENTATION.md`, `docs/IMPLEMENTATION.md` and `CLAUDE.md` are updated: 13 tools, the new results, and the limits from section 6.
