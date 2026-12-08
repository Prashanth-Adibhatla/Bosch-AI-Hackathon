"""Hybrid score: combines the four detectors into Normal / Suspicious / Critical (BGL).

    python -m logpulse.detect.fusion             # writes data/scores/hybrid_bgl.parquet and hybrid_incidents_bgl.json

    final = 1 - (1 - w1*s1) * (1 - w2*s2) * (1 - w3*s3) * (1 - w4*s4)

One strong detector is enough for a high score, and agreement raises it further.
Weights and limits come from models/fusion_bgl.json, chosen on days 30-90 by eval/tune_fusion.py.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from logpulse.detect.noise_filter import Config, detect, incidents, real_flags
from logpulse.features import windows
from logpulse.features.scores import SCORES, load_scores, save_scores, to_unit
from logpulse.parse.pipeline import PROCESSED, ROOT

DETECTORS = ("statistical", "iforest", "lstm", "semantic")
SETTINGS = ROOT / "models" / "fusion_bgl.json"
TAIL = 0.95


def tail(s: np.ndarray) -> np.ndarray:
    """Isolation Forest and LSTM scores are ranks, so an ordinary window has 0.5. Only the top 5% counts as a signal."""
    return np.clip((s - TAIL) / (1 - TAIL), 0, 1)


def z_reference(win, det: dict, real: np.ndarray) -> np.ndarray:
    a, b = (d * 24 * 60 // win.minutes for d in (30, 90))
    return det["z_err"][a:b][real[a:b]]


def statistical(win, det: dict, real: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """0 where the noise filter sees nothing, otherwise 0.5-1 by how far errors are above normal (rank, days 30-90)."""
    z, out = det["z_err"], np.zeros(real.shape)
    out[real] = 0.5 + 0.5 * to_unit(z[real], ref)
    return out


def signals(win) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(w, g, S): S has one column per detector, for every window and group where any of them signals."""
    cfg = Config()
    det = detect(win, cfg)
    real = real_flags(win, det, cfg)
    parts = [statistical(win, det, real, z_reference(win, det, real))]
    for name in DETECTORS[1:]:
        path = SCORES / f"{name}_bgl.parquet"
        if not path.exists():
            module = "deeplog" if name == "lstm" else name
            raise SystemExit(f"{path} is missing. Run: python -m logpulse.detect.{module}")
        s = load_scores(path, win)
        parts.append(s if name == "semantic" else tail(s))
    w, g = np.nonzero(np.logical_or.reduce([p > 0 for p in parts]))
    return w, g, np.column_stack([p[w, g] for p in parts])


def fuse(S: np.ndarray, weights) -> np.ndarray:
    return 1 - np.prod(1 - np.asarray(weights) * S, axis=1)


def per_window(score: np.ndarray, w: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros(n)
    np.maximum.at(out, w, score)
    return out


def level(score: float, cfg: dict) -> str:
    return "Critical" if score >= cfg["critical"] else "Suspicious" if score >= cfg["suspicious"] else "Normal"


def main():
    if not SETTINGS.exists():
        raise SystemExit("No fusion settings yet. Run: python -m logpulse.eval.tune_fusion")
    cfg = json.loads(SETTINGS.read_text())
    win = windows.build(pd.read_parquet(PROCESSED / "bgl_events.parquet", columns=windows.COLUMNS))
    w, g, S = signals(win)
    f = fuse(S, [cfg["weights"][d] for d in DETECTORS])
    df = pd.DataFrame({"window_start": win.start_of(w), "node_group": np.array(win.groups)[g], "score": f,
                       "level": [level(x, cfg) for x in f]} | {d: S[:, i] for i, d in enumerate(DETECTORS)})
    path = save_scores(df, "hybrid", extra=["level", *DETECTORS])
    top = per_window(f, w, win.n)
    rows = []
    for k, (i, j) in enumerate(incidents(top >= cfg["suspicious"], Config().merge_gap_min // win.minutes), 1):
        a, b = np.searchsorted(w, [i, j + 1])
        r = a + int(np.argmax(f[a:b]))
        rows.append({"hybrid_id": f"H-{k:04d}", "window_start": win.start_of(i).isoformat(), "window_end": win.end_of(j).isoformat(),
                     "level": level(f[r], cfg), "score": round(float(f[r]), 3), "component": win.groups[g[r]],
                     "detectors": {d: round(float(S[r, c]), 3) for c, d in enumerate(DETECTORS)}})
    (SCORES / "hybrid_incidents_bgl.json").write_text(json.dumps(rows, indent=1))
    print(f"{len(df):,} window scores written to {path}")
    print(f"{len(rows)} incidents:", pd.Series([r["level"] for r in rows]).value_counts().to_dict())


if __name__ == "__main__":
    main()
