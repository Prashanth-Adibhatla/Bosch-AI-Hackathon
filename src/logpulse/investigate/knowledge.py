"""The knowledge base the Milestone 3 agents search (RAG), in pgvector next to the chain library.

    python -m logpulse.investigate.knowledge          # build or rebuild

What is embedded (MiniLM, 384 numbers each):
  message   every BGL message type, with how often and where it occurs
  incident  one summary per past failure episode before the replay days: when, how long, how many
            midplanes, what type and which messages. The failure labels stand in for an operator's
            incident records, so this file reads them.
The chain library (table `chains`) is the third source; early_warning/library.py fills it.
Raw log lines are not embedded: the agents fetch them from the parsed log by message type and time.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from psycopg.types.json import Jsonb

from logpulse.early_warning import store
from logpulse.early_warning.chains import clean
from logpulse.early_warning.config import EVENTS, LABELS, REPLAY_FROM
from logpulse.early_warning.embed import embed
from logpulse.eval.episodes import failure_episodes
from logpulse.parse.pipeline import PROCESSED

SCHEMA = """
CREATE TABLE IF NOT EXISTS knowledge (
    id        bigserial PRIMARY KEY,
    kind      text NOT NULL,                 -- message or incident
    ref       text NOT NULL,                 -- message-type ID (E12) or incident ID (I0042)
    title     text NOT NULL,
    body      text NOT NULL,                 -- the text that was embedded
    meta      jsonb NOT NULL,
    embedding vector(384) NOT NULL,
    UNIQUE (kind, ref)
);
CREATE INDEX IF NOT EXISTS knowledge_embedding ON knowledge USING hnsw (embedding vector_cosine_ops);
"""


def migrate(conn) -> None:
    store.migrate(conn)
    conn.execute(SCHEMA)


def search(conn, vector: np.ndarray, kind: str, k: int = 5) -> list[dict]:
    return conn.execute(
        "SELECT kind, ref, title, body, meta, 1 - (embedding <=> %s) AS similarity FROM knowledge "
        "WHERE kind = %s ORDER BY embedding <=> %s LIMIT %s", (vector, kind, vector, k)).fetchall()


def lookup(conn, kind: str, ref: str) -> dict | None:
    return conn.execute("SELECT kind, ref, title, body, meta FROM knowledge WHERE kind = %s AND ref = %s", (kind, ref)).fetchone()


# ---------- building ----------
def messages() -> list[dict]:
    t = pd.read_parquet(PROCESSED / "bgl_templates.parquet")
    return [{"kind": "message", "ref": r.template_id, "title": str(r.template)[:200],
             "body": f"{clean(str(r.template))} (log level {r.levels}, component {r.services})",
             "meta": {"count": int(r.count), "error_share": round(float(r.error_share), 3), "levels": str(r.levels),
                      "components": str(r.services), "first_seen": str(r.first_seen)[:16], "last_seen": str(r.last_seen)[:16]}}
            for r in t.itertuples()]


def incidents() -> list[dict]:
    ev = pd.read_parquet(EVENTS, columns=["event_id", "ts", "node_group", "template_id", "template"])
    first = ev.ts.min().floor("D")
    labels = pd.read_parquet(LABELS)
    alerts = ev.merge(labels[labels.is_alert], on="event_id")
    alerts = alerts[alerts.ts < first + pd.Timedelta(days=REPLAY_FROM)]
    episodes = failure_episodes(alerts[["ts", "node_group"]])
    out = []
    for k, e in enumerate(episodes.itertuples(), 1):
        a = alerts[(alerts.ts >= e.start) & (alerts.ts <= e.end)]
        types = a.alert_type.astype(str).value_counts()
        top = a.template.astype(str).value_counts().head(3)
        mids = a.groupby(a.node_group.astype(str)).ts.min().sort_values()
        minutes = round((e.end - e.start).total_seconds() / 60, 1)
        body = (f"Failure of type {', '.join(types.index[:2])} on {len(mids)} midplane{'s' * (len(mids) > 1)} "
                f"lasting {minutes:g} minutes. Messages: " + "; ".join(clean(m) for m in top.index))
        out.append({"kind": "incident", "ref": f"I{k:04d}", "title": f"{e.start:%d %b %Y %H:%M}: {types.index[0]} on {len(mids)} midplanes",
                    "body": body, "meta": {
                        "start": str(e.start)[:19], "end": str(e.end)[:19], "minutes": minutes, "alert_lines": int(e.lines),
                        "failure_types": types.head(3).to_dict(), "midplanes": len(mids), "first_midplane": mids.index[0],
                        "first_midplanes": list(mids.index[:5]), "main_messages": {m: int(n) for m, n in top.items()}}})
    return out


def text(s: str) -> str:
    """Postgres text cannot hold NUL bytes, and some BGL messages contain them."""
    return s.replace("\x00", "")


def main():
    t0 = time.time()
    records = messages() + incidents()
    vectors = embed([r["body"] for r in records])
    with store.connect() as conn:
        migrate(conn)
        conn.execute("TRUNCATE knowledge RESTART IDENTITY")
        with conn.cursor().copy("COPY knowledge (kind, ref, title, body, meta, embedding) FROM STDIN WITH (FORMAT BINARY)") as copy:
            copy.set_types(["text", "text", "text", "text", "jsonb", "vector"])
            for r, v in zip(records, vectors):
                copy.write_row([r["kind"], r["ref"], text(r["title"]), text(r["body"]), Jsonb(r["meta"]), v.astype(np.float32)])
        n = conn.execute("SELECT kind, count(*) FROM knowledge GROUP BY kind").fetchall()
    print(", ".join(f"{r['count']} {r['kind']}s" for r in n) + f" embedded in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
