"""Grouping accuracy of our templates against Loghub's hand-made 2k ground truth.

A line counts as correct only if its template groups exactly the same lines as the
ground-truth event does (the standard log-parsing metric).

    python -m logpulse.eval.template_accuracy
"""
from __future__ import annotations

import pandas as pd

from logpulse.parse.pipeline import SAMPLES, SIM_TH, sources
from logpulse.parse.templates import TemplateExtractor, normalise

TRUTH = {"bgl": "BGL_2k.log_structured.csv", "openstack": "OpenStack_2k.log_structured.csv"}


def grouping_accuracy(dataset: str, sim_th: float | None = None) -> dict:
    files, parse_line = sources(dataset, sample=True)
    miner = TemplateExtractor(sim_th=SIM_TH[dataset] if sim_th is None else sim_th)
    with open(files[0], encoding="utf-8", newline="\n") as f:
        pred = [miner.add(normalise(parse_line(line.rstrip("\r\n"))[0]["message"])) for line in f]
    truth = pd.read_csv(SAMPLES / TRUTH[dataset]).sort_values("LineId").EventId
    df = pd.DataFrame({"pred": pred, "truth": truth.values})
    size = df.groupby("pred").size()
    pure = df.groupby("pred").truth.nunique() == 1
    ok = df.pred.map(pure) & (df.pred.map(size) == df.truth.map(df.groupby("truth").size()))
    return {"dataset": dataset, "accuracy": round(float(ok.mean()), 4), "templates": len(size),
            "truth_templates": int(df.truth.nunique())}


if __name__ == "__main__":
    for d in TRUTH:
        print(grouping_accuracy(d))
