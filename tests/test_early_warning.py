"""Early-warning building blocks that need neither the database nor the trained model."""
import numpy as np
import pandas as pd

from logpulse.early_warning import chains, features, risk
from logpulse.early_warning.config import LAGS
from logpulse.early_warning.train import targets

T0 = pd.Timestamp("2005-07-01 10:00", tz="UTC")


def events(rows):
    """rows: (minutes after T0, midplane, template, is_error)."""
    return pd.DataFrame([{"ts": T0 + pd.Timedelta(minutes=m), "node_group": g, "is_error": e, "is_continuation": False,
                          "template_id": t, "template": f"message {t}"} for m, g, t, e in rows])


def test_rows_carry_the_earlier_windows_of_the_same_midplane():
    ev = events([(1, "R00-M0", "E1", False), (6, "R00-M0", "E2", True), (6, "R01-M0", "E1", False), (11, "R00-M0", "E1", False)])
    rows = features.build(ev, ["E1", "E2"])
    size = len(features.TOTALS) + 2
    assert rows.X.shape[1] == LAGS * size + len(features.CONTEXT)
    last = rows.keys.index[(rows.keys.component == "R00-M0") & (rows.keys.window_start == T0 + pd.Timedelta(minutes=10))][0]
    x = rows.X[last].toarray()[0]
    assert x[len(features.TOTALS)] == 1                       # window t: E1 once
    assert x[size + len(features.TOTALS) + 1] == 1            # window t-1: E2 once
    assert x[size + 1] == 1                                   # window t-1: one error line
    other = rows.keys.index[rows.keys.component == "R01-M0"][0]
    assert rows.X[other].toarray()[0][size:2 * size].sum() == 0  # R01-M0 was silent before: zeros, not R00-M0's counts


def test_latest_keeps_only_the_newest_window():
    ev = events([(1, "R00-M0", "E1", False), (7, "R00-M0", "E1", False), (8, "R02-M1", "E1", False)])
    latest = features.build(ev, ["E1"]).latest()
    assert set(latest.keys.component) == {"R00-M0", "R02-M1"} and latest.keys.window_start.nunique() == 1


def test_targets_skip_failing_midplanes_and_find_the_next_failure():
    keys = pd.DataFrame({"window_start": [T0, T0 + pd.Timedelta(hours=3)], "component": ["R00-M0", "R00-M0"]})
    alerts = pd.DataFrame({"ts": [T0 + pd.Timedelta(minutes=40), T0 + pd.Timedelta(hours=3, minutes=2)], "component": ["R00-M0"] * 2})
    episodes = pd.DataFrame({"component": ["R00-M0", "R00-M0"], "start": alerts.ts, "end": alerts.ts, "failure_type": ["KERNMNTF", "APPSEV"]})
    t = targets(keys, alerts, episodes)
    assert t.eligible.tolist() == [True, False]               # the second window already contains an alert
    assert t.y.tolist() == [True, False]
    assert t.minutes_to_failure[0] == 35 and t.failure_type[0] == "KERNMNTF"


def test_chain_text_drops_numbers_and_names():
    names = features.TOTALS + ["E1"]
    size = len(names)
    credits = np.zeros(LAGS * size + len(features.CONTEXT))
    counts = np.zeros_like(credits)
    credits[size * 1 + 3], counts[size * 1 + 3] = 0.2, 4           # E1 in window t-1
    chain = chains.from_credits(credits, counts, names, {"E1": "ciod: failed to read message prefix on 172.16.96.116:33569"})
    assert [s["minutes_before"] for s in chain["steps"]] == [10, 5, 0]
    text = chains.describe(chain)
    assert "ciod: failed to read message prefix on" in text and "172" not in text
    assert chains.messages(chain) == ["ciod: failed to read message prefix on 172.16.96.116:33569"]


def test_risk_uses_similar_outcomes_and_compares_with_the_usual_rate():
    near = [{"id": i, "component": "R00-M0", "window_start": T0, "similarity": 0.9, "failed": i < 4,
             "minutes_to_failure": 20.0, "failure_type": "APPSEV"} for i in range(5)]
    r = risk.assess(0.1, near, base_rate=0.05)
    assert r["similar"] == 5 and r["similar_failed"] == 4
    assert r["probability"] == round((4 + 5 * 0.1) / 10, 4) and r["level"] == "High"
    assert risk.assess(0.05, [], 0.05)["level"] == "Low"
    far = [n | {"similarity": 0.2} for n in near]
    assert risk.assess(0.05, far, 0.05)["similar"] == 0         # too dissimilar to count
