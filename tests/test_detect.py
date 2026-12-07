import numpy as np
import pandas as pd
import pytest

from logpulse.agents.graph import build as build_graph
from logpulse.detect.duration import slow_operations
from logpulse.detect.noise_filter import DETECTORS, Config, detect, incidents, real_flags
from logpulse.detect.zscore import rolling_z
from logpulse.eval.episodes import failure_episodes
from logpulse.eval.lead_time import score
from logpulse.features import windows

T0 = pd.Timestamp("2020-01-01", tz="UTC")
CFG = Config(history_days=1, warmup_days=0.25, min_history_days=0.1)


def events(seed=0, hours=48):
    """Steady INFO traffic on three groups plus one error burst with a new template."""
    rng = np.random.default_rng(seed)
    n = hours * 60
    df = pd.DataFrame({"ts": T0 + pd.to_timedelta(np.sort(rng.uniform(0, n, n * 3)), unit="min"),
                       "node_group": rng.choice(["a", "b", "c"], n * 3), "level": "INFO", "template_id": "E1"})
    burst = pd.DataFrame({"ts": T0 + pd.to_timedelta(40 * 60 + np.linspace(1, 9, 50), unit="min"),
                          "node_group": "b", "level": "FATAL", "template_id": "E2"})
    df = pd.concat([df, burst]).sort_values("ts", ignore_index=True)
    return df.assign(event_id=range(1, len(df) + 1), is_error=df.level.eq("FATAL"), is_continuation=False)


def test_burst_found_and_steady_traffic_filtered():
    win = windows.build(events())
    assert win.volume.sum() == len(events())
    real = real_flags(win, detect(win, CFG), CFG)
    assert {win.groups[g] for g in np.flatnonzero(real.any(0))} == {"b"}
    assert incidents(real.any(1), 6) == [(480, 481)]


def test_detectors_do_not_look_ahead():
    ev = events()
    cut = T0 + pd.Timedelta(hours=40, minutes=5)
    full, part = windows.build(ev), windows.build(ev[ev.ts < cut])
    a, b = detect(full, CFG), detect(part, CFG)
    for d in DETECTORS:
        assert (a[d][:part.n] == b[d]).all(), d
    assert (real_flags(full, a, CFG)[:part.n] == real_flags(part, b, CFG)).all()


def test_rolling_z_matches_direct_computation():
    x = np.random.default_rng(1).poisson(5, (60, 1))
    z, lx = rolling_z(x, 20, 5), np.log1p(x[:, 0])
    past = lx[30:50]
    assert z[50, 0] == pytest.approx((lx[50] - past.mean()) / max(past.std(), 0.5))
    assert (z[:5] == 0).all()


def grid(days=10):
    ev = pd.DataFrame({"ts": [T0, T0 + pd.Timedelta(days=days) - pd.Timedelta(minutes=1)], "node_group": "a", "level": "INFO",
                       "is_error": False, "is_continuation": False, "template_id": "E1", "event_id": [1, 2]})
    return windows.build(ev)


def scored(flag_minutes, alert_minutes):
    win = grid()
    f = np.zeros(win.n, bool)
    f[[m // 5 for m in flag_minutes]] = True
    ep = failure_episodes(pd.DataFrame({"ts": [T0 + pd.Timedelta(minutes=m) for m in alert_minutes], "node_group": "a"}))
    return score(f, win, ep, 0, win.n, chance_runs=0)


def test_lead_time_counts_from_window_close():
    s = scored([1000], [1025])
    assert (s["early"], s["lead_median_min"], s["precision"]) == (1.0, 20.0, 1.0)


def test_signal_in_same_window_as_failure_is_not_early():
    s = scored([1000], [1003])
    assert (s["early"], s["recall"]) == (0.0, 1.0)


def test_previous_failures_own_window_is_not_an_early_warning():
    assert scored([1000], [1001, 1040])["early"] == 0.0


def test_signal_outside_horizon_is_a_false_alarm():
    s = scored([1000], [1200])
    assert (s["early"], s["recall"], s["precision"]) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("linked", [True, False])
def test_chance_baseline_separates_real_from_random_warnings(linked):
    rng = np.random.default_rng(3)
    win = grid(60)
    alerts = np.sort(rng.choice(np.arange(200, 60 * 1440 - 200, 120), 150, replace=False))
    at = alerts - 20 if linked else rng.integers(0, 60 * 1440, 150)
    f = np.zeros(win.n, bool)
    f[at // 5] = True
    f[alerts // 5] = True  # alarms during failures must not matter for the early-warning test
    ep = failure_episodes(pd.DataFrame({"ts": T0 + pd.to_timedelta(alerts, unit="min"), "node_group": "a"}))
    s = score(f, win, ep, 0, win.n, chance_runs=200)
    assert (s["early_p"] < 0.01) == linked
    if not linked:
        assert abs(s["early"] - s["early_chance"]) < 0.1


def test_slow_operation():
    v = list(20 + np.random.default_rng(0).normal(0, 0.3, 100)) + [40.0]
    d = slow_operations(pd.DataFrame({"op": "spawn", "s": v}), "op", "s")
    assert d.slow.tolist() == [False] * 100 + [True]


def test_graph_runs_without_labels_and_evidence_points_to_real_lines(tmp_path):
    from logpulse.parse.pipeline import SAMPLES
    out = build_graph().invoke({"dataset": "openstack", "sample": True, "out_dir": str(tmp_path)})
    assert out["detection_report"]["incidents"] == len(out["evidence_packs"])
    raw = (SAMPLES / "OpenStack_2k.log").read_text().split("\n")
    for p in out["evidence_packs"]:
        assert all(" ".join(s["text"].split()) in " ".join(raw[s["line_no"] - 1].split()) for s in p["sample_lines"])
