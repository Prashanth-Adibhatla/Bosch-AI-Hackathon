"""LSTM, semantic and advisor logic that runs without torch, chromadb or an API key."""
import numpy as np
import pandas as pd
import pytest

from logpulse.advise.checks import verify
from logpulse.advise.risk import assess
from logpulse.detect.deeplog import PAD, UNK, prepare, window_scores
from logpulse.detect.fusion import fuse, level, tail
from logpulse.detect.semantic import template_novelty
from logpulse.eval.outcomes import outcome
from logpulse.features import windows
from logpulse.features.scores import load_scores, save_scores
from logpulse.parse.known import TemplateIndex

T0 = pd.Timestamp("2005-06-03", tz="UTC")


def events(rows):
    d = pd.DataFrame(rows, columns=["min", "node_group", "template_id"])
    return pd.DataFrame({"event_id": range(len(d)), "ts": T0 + pd.to_timedelta(d["min"], unit="min"), "node_group": d.node_group,
                         "level": "INFO", "is_error": False, "is_continuation": False, "template_id": d.template_id})


def test_sequences_stay_inside_their_group_and_drop_repeats():
    ev = events([(0, "B", "E1"), (0.5, "B", "E1"), (1, "A", "E2"), (2, "B", "E2"), (31 * 1440, "A", "E9")])
    seq, vocab, _, groups = prepare(ev, history=2)
    assert groups == ["A", "B"] and set(vocab) == {"E1", "E2"}
    assert seq.tokens.tolist() == [PAD, PAD, vocab["E2"], UNK, PAD, PAD, vocab["E1"], vocab["E2"]]
    assert seq.target.tolist() == [2, 3, 6, 7]


def test_window_grid_matches_the_detectors_and_scores_round_trip(tmp_path):
    ev = events([(1, "A", "E1"), (7, "B", "E2"), (8, "B", "E3")])
    win = windows.build(ev)
    seq, _, start, groups = prepare(ev, history=2)
    d = window_scores(np.array([1.0, 2.0, 4.0]), np.zeros(3, bool), seq)
    assert start == win.start and groups == win.groups
    d["score"], d["window_start"], d["node_group"] = d.raw / 10, win.start_of(d.w), np.array(groups)[d.g]
    assert load_scores(save_scores(d, "x", out_dir=tmp_path), win).tolist() == [[0.1, 0], [0, 0.3]]
    d["score"] = 2.0
    with pytest.raises(ValueError):
        save_scores(d, "x", out_dir=tmp_path)


def test_semantic_novelty_looks_only_back():
    v = np.array([[1.0, 0], [0, 1.0], [0, 1.0]])
    assert template_novelty(v, np.array([0, 1, 2])).tolist() == [1, 1, 0]
    assert template_novelty(v, np.array([0, 1, 1])).tolist() == [1, 1, 1]


def test_outcomes():
    m = lambda x: T0 + pd.Timedelta(minutes=x)
    ep = pd.DataFrame({"start": [m(100)], "end": [m(120)]})
    assert outcome(m(100), m(105), ep)["outcome"] == "failing"
    assert outcome(m(60), m(65), ep) == {"outcome": "failure_soon", "minutes_to_failure": 35.0}
    assert outcome(m(10), m(15), ep)["outcome"] == outcome(m(125), m(130), ep)["outcome"] == "none"


def test_risk_counts_neighbours():
    history = {"failing": 50, "failure_soon": 10, "none": 40}
    assert assess([{"outcome": "failing"}] * 10, history)["level"] == "High"
    assert assess([{"outcome": "none"}] * 10, history)["level"] == "Low"
    assert assess([], history)["level"] == "Unknown"


def test_skeptic_drops_unsupported_claims():
    ev = {"E1": {"tool": "detect_anomalies", "asked": {}, "result": {"component": "R02-M1", "errors": 1200, "p": 0.73, "cpu": 81.64, "at": "2026-12-08 16:40:11", "host": "web-01"}},
          "E2": {"tool": "suggest_actions", "asked": {}, "result": {"action": "Check the link cards."}}}
    c = lambda text, *ids, kind="what_happened": {"kind": kind, "text": text, "citations": list(ids)}
    good = [c("R02-M1 logged 1,200 errors (73%).", "E1"), c("CPU was 81.6 at 16:40 on web-01.", "E1"), c("Check the link cards (E2).", "E2", kind="next_step")]
    bad = [c("R02-M1 logged 1,300 errors.", "E1"), c("R03-M1 failed.", "E1"), c("R02-M0 failed.", "E1"), c("It failed.", "E7"), c("It failed."),
           c("CPU was 91.6.", "E1"), c("It began at 16:41.", "E1"), c("web-02 failed.", "E1"), c("db-main failed.", "E1"), c("Replace the rack.", "E1", kind="next_step"),
           c("R02-M1 warned early.", "E1", kind="early_warning")]
    kept, dropped = verify(good + bad, ev, {"web-01", "web-02", "db-main"})
    assert kept == good and len(dropped) == len(bad)
    ev["E3"] = {"tool": "find_similar_incidents", "asked": {}, "result": {"match": "weak: only resemble it"}}
    kept, dropped = verify([c("This happened before.", "E3"), c("Earlier incidents are only weak matches.", "E3")], ev)
    assert len(kept) == len(dropped) == 1


def test_fusion_one_strong_signal_is_enough_and_agreement_adds():
    S = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [0.5, 0, 0, 0], [0.5, 1, 0, 0]])
    f = fuse(S, [0.9, 0.5, 0.5, 0.5])
    assert np.allclose(f, [0, 0.9, 0.45, 0.725])
    assert np.allclose(tail(np.array([0.5, 0.95, 0.975, 1.0])), [0, 0, 0.5, 1])
    assert [level(x, {"suspicious": 0.4, "critical": 0.9}) for x in (0.1, 0.45, 0.95)] == ["Normal", "Suspicious", "Critical"]


def test_uploaded_messages_match_known_templates_but_new_ones_stay_new():
    index = TemplateIndex({"E1": "<*>", "E2": "fan <*> failed", "E3": "<*> <*> <*> <*>"}, {"fan <*> failed": "E2"})
    new = {}
    assert index.find("fan 7 failed", new) == "E2" and index.find("fan A7 failed", new) == "E2"
    assert index.find("coolant pump speed dropping", new) == "N1" == index.find("coolant pump speed dropping", new)
    assert index.find("fan 7 and pump 3 failed", new) == "N2"
