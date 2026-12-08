"""PostgreSQL + pgvector: the chain library, live windows and early warnings.

Tables
  chains        past chains of events with what followed them (the memory the agents search)
  runs          one row per live run (replay), with its simulated clock
  live_windows  system totals per 5-minute window of a run (dashboard charts)
  warnings      early warnings per midplane: opened, updated while candidates continue, closed when quiet
"""
from __future__ import annotations

import json
from contextlib import contextmanager

import numpy as np
import pandas as pd
import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .config import DB_URL, EMBED_DIM

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chains (
    id                 bigserial PRIMARY KEY,
    component          text        NOT NULL,
    window_start       timestamptz NOT NULL,
    known_at           timestamptz NOT NULL,      -- when the outcome was known; searches never look past it
    score              real        NOT NULL,      -- forest score, out of fold
    failed             boolean     NOT NULL,      -- a failure started on this midplane within the hour
    minutes_to_failure real,
    failure_type       text,
    chain              jsonb       NOT NULL,
    chain_text         text        NOT NULL,
    embedding          vector({EMBED_DIM}) NOT NULL
);
CREATE INDEX IF NOT EXISTS chains_embedding ON chains USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS runs (
    run_id      text PRIMARY KEY,
    started_at  timestamptz NOT NULL DEFAULT now(),
    source      text        NOT NULL,
    speed       real        NOT NULL,
    clock       timestamptz,                       -- end of the last processed window, in log time
    status      text        NOT NULL DEFAULT 'running'
);

CREATE TABLE IF NOT EXISTS live_windows (
    run_id       text        NOT NULL REFERENCES runs ON DELETE CASCADE,
    window_start timestamptz NOT NULL,
    lines        integer     NOT NULL,
    errors       integer     NOT NULL,
    active       integer     NOT NULL,
    candidates   integer     NOT NULL,
    top_risk     text,
    PRIMARY KEY (run_id, window_start)
);

CREATE TABLE IF NOT EXISTS warnings (
    id           bigserial PRIMARY KEY,
    run_id       text        NOT NULL REFERENCES runs ON DELETE CASCADE,
    component    text        NOT NULL,
    level        text        NOT NULL,             -- High, Medium or Low
    opened_at    timestamptz NOT NULL,             -- log time when the warning was raised
    updated_at   timestamptz NOT NULL,
    closed_at    timestamptz,
    probability  real        NOT NULL,
    lift         real        NOT NULL,             -- probability / usual failure rate
    evidence     jsonb       NOT NULL,             -- chain, similar past chains, correlated midplanes
    actions      jsonb       NOT NULL,
    summary      text        NOT NULL,
    written_by   text        NOT NULL
);
CREATE INDEX IF NOT EXISTS warnings_open ON warnings (run_id, component) WHERE closed_at IS NULL;
"""


def open_connection() -> psycopg.Connection:
    """A long-lived connection (the dashboard keeps one). Close it yourself."""
    conn = psycopg.connect(DB_URL, autocommit=True, row_factory=dict_row)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


@contextmanager
def connect():
    with open_connection() as conn:
        yield conn


def migrate(conn) -> None:
    conn.execute(SCHEMA)


# ---------- chain library ----------
def replace_chains(conn, records: list[dict], vectors: np.ndarray) -> None:
    conn.execute("TRUNCATE chains RESTART IDENTITY")
    cols = ["component", "window_start", "known_at", "score", "failed", "minutes_to_failure", "failure_type", "chain", "chain_text"]
    with conn.cursor().copy(f"COPY chains ({', '.join(cols)}, embedding) FROM STDIN WITH (FORMAT BINARY)") as copy:
        copy.set_types(["text", "timestamptz", "timestamptz", "float4", "bool", "float4", "text", "jsonb", "text", "vector"])
        for r, v in zip(records, vectors):
            copy.write_row([*(Jsonb(r[c]) if c == "chain" else r[c] for c in cols), v.astype(np.float32)])


def similar(conn, vector: np.ndarray, known_by: pd.Timestamp, k: int) -> list[dict]:
    """The k closest past chains whose outcome was known by `known_by`; similarity = 1 - cosine distance."""
    return conn.execute(
        """SELECT id, component, window_start, failed, minutes_to_failure, failure_type, chain_text,
                  1 - (embedding <=> %s) AS similarity
           FROM chains WHERE known_at <= %s ORDER BY embedding <=> %s LIMIT %s""",
        (vector.astype(np.float32), known_by, vector.astype(np.float32), k)).fetchall()


def library_summary(conn) -> dict:
    return conn.execute("SELECT count(*) AS chains, count(*) FILTER (WHERE failed) AS failed, "
                        "min(window_start) AS first, max(window_start) AS last FROM chains").fetchone()


# ---------- live runs ----------
def start_run(conn, run_id: str, source: str, speed: float) -> None:
    conn.execute("DELETE FROM runs WHERE run_id = %s", (run_id,))
    conn.execute("INSERT INTO runs (run_id, source, speed) VALUES (%s, %s, %s)", (run_id, source, speed))


def finish_run(conn, run_id: str, status: str = "finished") -> None:
    conn.execute("UPDATE runs SET status = %s WHERE run_id = %s", (status, run_id))


def record_window(conn, run_id: str, window: dict) -> None:
    conn.execute(
        """INSERT INTO live_windows (run_id, window_start, lines, errors, active, candidates, top_risk)
           VALUES (%(run_id)s, %(window_start)s, %(lines)s, %(errors)s, %(active)s, %(candidates)s, %(top_risk)s)
           ON CONFLICT (run_id, window_start) DO NOTHING""", window | {"run_id": run_id})
    conn.execute("UPDATE runs SET clock = %s WHERE run_id = %s", (window["clock"], run_id))


def open_warnings(conn, run_id: str) -> dict[str, dict]:
    rows = conn.execute("SELECT * FROM warnings WHERE run_id = %s AND closed_at IS NULL", (run_id,)).fetchall()
    return {r["component"]: r for r in rows}


def save_warning(conn, run_id: str, w: dict) -> None:
    """Insert a new warning, or update the open one with the same id."""
    values = w | {"run_id": run_id, "evidence": json.dumps(w["evidence"], default=str), "actions": json.dumps(w["actions"])}
    if w.get("id"):
        conn.execute("""UPDATE warnings SET level = %(level)s, updated_at = %(updated_at)s, probability = %(probability)s,
                        lift = %(lift)s, evidence = %(evidence)s, actions = %(actions)s, summary = %(summary)s,
                        written_by = %(written_by)s WHERE id = %(id)s""", values)
    else:
        conn.execute("""INSERT INTO warnings (run_id, component, level, opened_at, updated_at, probability, lift,
                        evidence, actions, summary, written_by)
                        VALUES (%(run_id)s, %(component)s, %(level)s, %(opened_at)s, %(updated_at)s, %(probability)s,
                        %(lift)s, %(evidence)s, %(actions)s, %(summary)s, %(written_by)s)""", values)


def close_warnings(conn, run_id: str, quiet_since: pd.Timestamp, now: pd.Timestamp) -> int:
    return conn.execute("UPDATE warnings SET closed_at = %s WHERE run_id = %s AND closed_at IS NULL AND updated_at < %s",
                        (now, run_id, quiet_since)).rowcount


# ---------- dashboard ----------
def runs(conn) -> list[dict]:
    return conn.execute("SELECT * FROM runs ORDER BY started_at DESC").fetchall()


def run_windows(conn, run_id: str) -> pd.DataFrame:
    return pd.DataFrame(conn.execute("SELECT * FROM live_windows WHERE run_id = %s ORDER BY window_start", (run_id,)).fetchall())


def run_warnings(conn, run_id: str) -> list[dict]:
    return conn.execute("SELECT * FROM warnings WHERE run_id = %s ORDER BY closed_at IS NOT NULL, "
                        "CASE level WHEN 'High' THEN 0 WHEN 'Medium' THEN 1 ELSE 2 END, updated_at DESC", (run_id,)).fetchall()
