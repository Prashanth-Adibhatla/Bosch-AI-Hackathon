"""Vector database of past BGL incidents (Chroma, stored in data/vectordb).

    python -m logpulse.advise.store              # build or rebuild it
    python -m logpulse.advise.store --show A-0525
"""
from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime, timezone

from logpulse.parse.pipeline import PROCESSED, ROOT

DATA = os.environ.get("LOGPULSE_DATA", "bgl")    # bgl, or bgl_sample for the 2k demo
HISTORY = PROCESSED / f"{DATA}_incident_history.json"
DB = ROOT / "data" / "vectordb"
NAME = f"{DATA}_incidents"
OUTCOMES = ("failing", "failure_soon", "none")


def epoch(ts: str) -> int:
    return int(datetime.fromisoformat(ts).timestamp())


def load_history() -> dict[str, dict]:
    if not HISTORY.exists():
        raise SystemExit(f"{HISTORY} is missing. Copy it from the team drive or run: python -m logpulse.eval.outcomes")
    return {r["incident"]["anomaly_id"]: r for r in json.loads(HISTORY.read_text())}


def describe(incident: dict) -> str:
    """Text that gets embedded: the messages, without numbers, addresses or node names."""
    texts = [f"{s['level']} {s['text']}" for s in incident["sample_lines"]] + [t["template"] for t in incident["top_templates"]]
    clean = (re.sub(r"\s+", " ", re.sub(r"<[^<>\s]*>|0x[0-9a-fA-F]+|\b\S*\d\S*", " ", t)).strip()[:160] for t in texts)
    return "\n".join(dict.fromkeys(c for c in clean if c))


def collection(create: bool = False):
    import chromadb
    from chromadb.config import Settings

    DB.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(DB), settings=Settings(anonymized_telemetry=False))
    exists = NAME in [getattr(c, "name", c) for c in client.list_collections()]
    if create:
        if exists:
            client.delete_collection(NAME)
        return client.create_collection(NAME, metadata={"hnsw:space": "cosine"})
    if not exists:
        raise SystemExit("The vector database is empty. Run: python -m logpulse.advise.store")
    return client.get_collection(NAME)


def build():
    history, col = load_history(), collection(create=True)
    ids = list(history)
    for i in range(0, len(ids), 100):
        part = [history[k] for k in ids[i:i + 100]]
        col.add(ids=ids[i:i + 100], documents=[describe(r["incident"]) for r in part],
                metadatas=[{"known_at": epoch(r["known_at"]), "outcome": r["outcome"]} for r in part])
    return col


def past(col, at: int) -> dict:
    """Outcome counts of everything already known at time `at` (epoch seconds)."""
    seen = [m["outcome"] for m in col.get(where={"known_at": {"$lte": at}}, include=["metadatas"])["metadatas"]]
    return {o: seen.count(o) for o in OUTCOMES}


def similar(col, text: str, at: int | None = None, k: int = 10) -> list[dict]:
    """Closest past incidents. With `at`, only those whose outcome was known by then."""
    where = None if at is None else {"known_at": {"$lte": at}}
    r = col.query(query_texts=[text], n_results=k, where=where, include=["metadatas", "distances"])
    return [{"anomaly_id": i, "similarity": round(1 - d, 3), "outcome": m["outcome"]}
            for i, d, m in zip(r["ids"][0], r["distances"][0], r["metadatas"][0])]


def show(incident_id: str) -> None:
    """Print one stored record and its nearest neighbours, for explaining the database."""
    col = collection()
    r = col.get(ids=[incident_id], include=["documents", "metadatas", "embeddings"])
    if not r["ids"]:
        raise SystemExit(f"No incident {incident_id} in the database")
    v, m = r["embeddings"][0], r["metadatas"][0]
    print(f"Collection: {NAME}, {col.count()} incidents\n")
    print(f"ID:        {incident_id}\nOutcome:   {m['outcome']}\nKnown at:  {datetime.fromtimestamp(m['known_at'], timezone.utc):%d %b %Y, %H:%M} UTC")
    print("Text:\n  " + r["documents"][0].replace("\n", "\n  "))
    print(f"Vector:    {len(v)} numbers, starting with {[round(float(x), 3) for x in v[:6]]}\n\nMost similar earlier incidents:")
    signal = epoch(load_history()[incident_id]["incident"]["first_signal_at"])
    for n in similar(col, r["documents"][0], signal, k=5):
        print(f"  {n['anomaly_id']}  similarity {n['similarity']:.3f}  {n['outcome']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--show", metavar="ID", help="print a stored incident instead of building")
    shown = ap.parse_args().show
    if shown:
        show(shown)
    else:
        print(f"{build().count()} incidents stored in {DB}")
