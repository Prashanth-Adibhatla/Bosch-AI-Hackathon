"""Raw logs -> <name>_events.parquet, _templates.parquet, _parse_report.json,
and _labels_EVAL_ONLY.parquet.

Labels live in their own file, so code that loads events cannot see them by accident.

    python -m logpulse.parse.pipeline bgl openstack      # full datasets
    python -m logpulse.parse.pipeline --sample bgl openstack
"""
from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import bgl, openstack
from .templates import TemplateExtractor, normalise, template_name

ROOT = Path(__file__).resolve().parents[3]
RAW, SAMPLES, PROCESSED = ROOT / "data/raw", ROOT / "data/samples", ROOT / "data/processed"
ERROR_LEVELS = {"ERROR", "SEVERE", "FATAL", "FAILURE", "CRITICAL"}
CHUNK = 250_000
# drain3 similarity needed to merge two messages into one template. Chosen on the 2k
# template ground truth (eval/template_accuracy.py), never on anomaly labels.
SIM_TH = {"bgl": 0.75, "openstack": 0.9}

_dict = pa.dictionary(pa.int32(), pa.string())
EVENT_SCHEMA = pa.schema([
    ("event_id", pa.int64()),        # unique in the dataset, in processing order
    ("ts", pa.timestamp("us", tz="UTC")),
    ("dataset", _dict),
    ("source_file", _dict),          # evidence only: OpenStack names reveal normal/abnormal
    ("line_no", pa.int64()),         # 1-based line in source_file
    ("node", _dict),
    ("node_group", _dict),           # BGL midplane (R02-M1) or Nova service
    ("service", _dict),              # BGL component (KERNEL) or Nova service
    ("logger", _dict),
    ("level", _dict),
    ("is_error", pa.bool_()),        # from the level, not from labels
    ("template_id", _dict),
    ("template", _dict),
    ("params", pa.list_(pa.string())),
    ("message", pa.string()),
    ("error_code", _dict),
    ("repaired", pa.bool_()),        # header was malformed but recovered
    ("is_continuation", pa.bool_()), # traceback line belonging to a previous event
    ("request_id", pa.string()),
    ("instance_id", pa.string()),
    ("http_method", _dict),
    ("endpoint", _dict),             # URL path with IDs replaced by {id}
    ("http_status", pa.int16()),
    ("response_time_s", pa.float64()),
    ("operation", _dict),
    ("operation_s", pa.float64()),
    ("used_ram_mb", pa.int32()),
    ("used_vcpus", pa.int16()),
])
LABEL_SCHEMA = pa.schema([("event_id", pa.int64()), ("is_alert", pa.bool_()), ("alert_type", _dict)])


def sources(dataset: str, sample: bool = False):
    """Files in chronological order, plus the line parser."""
    if dataset == "bgl":
        return [SAMPLES / "BGL_2k.log" if sample else RAW / "bgl/BGL.log"], bgl.parse_line
    if dataset == "openstack":
        d = RAW / "openstack"
        labels = d / "anomaly_labels.txt"
        if sample:
            return [SAMPLES / "OpenStack_2k.log"], openstack.parse_line
        files = [d / f"openstack_{n}.log" for n in ("abnormal", "normal1", "normal2")]
        return files, partial(openstack.parse_line, abnormal_instances=openstack.read_abnormal_instances(labels))
    raise ValueError(f"unknown dataset {dataset!r}")


def _column(rows: list[dict], field: pa.Field) -> pa.Array:
    values = [r.get(field.name) for r in rows]
    if pa.types.is_dictionary(field.type):
        return pa.array(values, pa.string()).dictionary_encode()
    return pa.array(values, field.type)


def run(dataset: str, sample: bool = False, out_dir: Path = PROCESSED, reuse: bool = False) -> dict:
    """Parse a dataset. With reuse=True, keep outputs newer than the raw logs and parser code."""
    started = time.time()
    files, parse_line = sources(dataset, sample)
    name = f"{dataset}_sample" if sample else dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "events": out_dir / f"{name}_events.parquet",
        "templates": out_dir / f"{name}_templates.parquet",
        "labels": out_dir / f"{name}_labels_EVAL_ONLY.parquet",
        "report": out_dir / f"{name}_parse_report.json",
    }
    if reuse and all(p.exists() for p in paths.values()):
        inputs = [*files, *Path(__file__).parent.glob("*.py")]
        if min(p.stat().st_mtime for p in paths.values()) > max(p.stat().st_mtime for p in inputs):
            return {"report": json.loads(paths["report"].read_text()), "paths": {k: str(v) for k, v in paths.items()}}
    miner = TemplateExtractor(sim_th=SIM_TH[dataset])
    late = {"ts", "dataset", "is_error", "template_id", "template", "params"}
    direct = [f for f in EVENT_SCHEMA if f.name not in late]
    batches, labels, failed = [], [], []
    rows: list[dict] = []
    total = repaired = empty = out_of_order = 0
    last_ts = None

    def flush():
        if not rows:
            return
        cols = {f.name: _column(rows, f) for f in direct}
        cols["ts"] = pa.array([r["ts_us"] for r in rows], pa.int64())
        cols["tid"] = pa.array([r["tid"] for r in rows], pa.int32())
        batches.append(pa.table(cols))
        rows.clear()

    for path in files:
        # newline="\n": only real line feeds end a line, so line_no matches `sed -n`.
        with open(path, encoding="utf-8", errors="replace", newline="\n") as fh:
            for line_no, line in enumerate(fh, 1):
                total += 1
                parsed = parse_line(line.rstrip("\r\n"))
                if parsed is None:
                    failed.append({"file": path.name, "line_no": line_no, "text": line[:300]})
                    continue
                ev, lab = parsed
                ev["message"] = normalise(ev["message"])
                ev["tid"] = miner.add(ev["message"])
                ev["event_id"] = total
                ev["source_file"] = path.name
                ev["line_no"] = line_no
                ev.setdefault("is_continuation", False)
                repaired += ev["repaired"]
                empty += not ev["message"]
                out_of_order += last_ts is not None and ev["ts_us"] < last_ts
                last_ts = ev["ts_us"]
                labels.append((total, lab["is_alert"], lab["alert_type"]))
                rows.append(ev)
                if len(rows) >= CHUNK:
                    flush()
    flush()
    if not batches:
        raise RuntimeError(f"no line of {dataset} could be parsed")

    # Second pass: template text is final now, so fill in text and parameters.
    texts = miner.texts()
    with pq.ParquetWriter(paths["events"], EVENT_SCHEMA, compression="zstd") as writer:
        for b in batches:
            tids = b["tid"].to_pylist()
            msgs = b["message"].to_pylist()
            level = b["level"].cast(pa.string())
            cols = {f.name: b[f.name] for f in direct}
            cols["ts"] = b["ts"].cast(EVENT_SCHEMA.field("ts").type)
            cols["dataset"] = pa.array([dataset] * len(b)).dictionary_encode()
            cols["is_error"] = pc.is_in(level, pa.array(sorted(ERROR_LEVELS)))
            cols["template_id"] = pa.array([template_name(t) for t in tids]).dictionary_encode()
            cols["template"] = pa.array([texts[t] for t in tids]).dictionary_encode()
            cols["params"] = pa.array([miner.params(m, t, texts) for m, t in zip(msgs, tids)], pa.list_(pa.string()))
            writer.write_table(pa.table([cols[f.name] for f in EVENT_SCHEMA], schema=EVENT_SCHEMA))
    del batches

    ids, alerts, kinds = zip(*labels)
    pq.write_table(
        pa.table([pa.array(ids, pa.int64()), pa.array(alerts), pa.array(kinds, pa.string()).dictionary_encode()],
                 schema=LABEL_SCHEMA), paths["labels"], compression="zstd")

    ev = pd.read_parquet(paths["events"], columns=["event_id", "ts", "template_id", "template", "service", "level",
                                                    "is_error", "node"])
    templates = (
        ev.groupby("template_id", observed=True)
        .agg(template=("template", "first"), count=("event_id", "size"), first_seen=("ts", "min"),
             last_seen=("ts", "max"), first_event_id=("event_id", "min"), error_share=("is_error", "mean"),
             nodes=("node", "nunique"), services=("service", lambda s: ",".join(sorted(s.astype(str).unique()))),
             levels=("level", lambda s: ",".join(sorted(s.astype(str).unique()))))
        .reset_index().sort_values("count", ascending=False)
    )
    templates.to_parquet(paths["templates"], index=False)

    report = {
        "dataset": name, "files": [p.name for p in files],
        "lines_total": total, "lines_parsed": len(ev), "lines_failed": len(failed), "failed_examples": failed[:20],
        "lines_repaired": int(repaired), "lines_empty_message": int(empty), "out_of_order": int(out_of_order),
        "time_start": ev.ts.min().isoformat(), "time_end": ev.ts.max().isoformat(),
        "templates": len(templates), "nodes": int(ev.node.nunique()),
        "services": {str(k): int(v) for k, v in ev.service.value_counts().items()},
        "levels": {str(k): int(v) for k, v in ev.level.value_counts().items()},
        "seconds": round(time.time() - started, 1),
    }
    paths["report"].write_text(json.dumps(report, indent=2))
    return {"report": report, "paths": {k: str(v) for k, v in paths.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", choices=["bgl", "openstack"])
    ap.add_argument("--sample", action="store_true", help="use the 2k-line samples")
    args = ap.parse_args()
    for d in args.datasets:
        print(json.dumps(run(d, args.sample)["report"], indent=2))


if __name__ == "__main__":
    main()
