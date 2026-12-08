import numpy as np
import pandas as pd

from logpulse.detect import iforest
from logpulse.features import windows


def test_storm_is_unusual_and_shap_names_its_template():
    t0 = pd.Timestamp("2005-06-03", tz="UTC")
    rng = np.random.default_rng(0)
    rows = [(h * 60, "A", t) for h in range(95 * 24) for t in ("E1", "E2") for _ in range(rng.integers(1, 4))]
    rows += [(5 * 1440, "A", "E3")] * 2 + [(92 * 1440 + 10, "A", "E3")] * 200 + [(93 * 1440 + 10, "A", "E9")]
    d = pd.DataFrame(sorted(rows), columns=["m", "node_group", "template_id"])
    win = windows.build(pd.DataFrame({"event_id": range(len(d)), "ts": t0 + pd.to_timedelta(d.m, unit="min"), "node_group": d.node_group,
                                      "level": "INFO", "is_error": False, "is_continuation": False, "template_id": d.template_id}))
    tab = iforest.table(win)
    assert "E9" not in tab.features                              # only templates from the training days are columns
    assert tab.counts[:, tab.features.index("untrained_types")].sum() == 1
    storm = 92 * 1440 + 10
    pack = {"window_start": (t0 + pd.Timedelta(minutes=storm)).isoformat(), "window_end": (t0 + pd.Timedelta(minutes=storm + 5)).isoformat(),
            "components": ["A"]}
    iforest.add_to_packs([pack], win)
    assert pack["iforest"]["score"] > 0.99
    assert {"feature": "E3", "count": 200} in [{k: f[k] for k in ("feature", "count")} for f in pack["shap_top_features"]]
