"""Web researcher: asks Gemini with its built-in Google Search for posts about the messages.

Only cleaned message text leaves the machine: numbers, addresses, node and midplane names are
removed first (chains.clean). Answers are cached in Postgres (table web_cache), so a repeated
question costs nothing and the demo also works without a connection once it has run.
The results are posts found online, not verified fixes.
"""
from __future__ import annotations

import hashlib
import os

from psycopg.types.json import Jsonb

from logpulse.advise.llm import MODELS, REASONS, Unavailable
from logpulse.early_warning.chains import clean

SCHEMA = """
CREATE TABLE IF NOT EXISTS web_cache (
    key        text PRIMARY KEY,
    query      text NOT NULL,
    summary    text NOT NULL,
    sources    jsonb NOT NULL,
    model      text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
"""
SYSTEM = "IBM Blue Gene/L supercomputer"
TIMEOUT_MS = 40_000


def query_for(messages: list[str]) -> str:
    said = list(dict.fromkeys(m for m in (clean(x) for x in messages) if len(m) > 8))[:3]
    if not said:
        raise ValueError("no message text to search for")
    return (f"{SYSTEM} log messages: " + "; ".join(f'"{m}"' for m in said)
            + ". What do these messages mean, what usually causes them, and how do administrators fix it?")


def research(conn, messages: list[str]) -> dict:
    """{"query", "summary", "sources": [{"title", "url"}], "model", "cached"}. Raises Unavailable."""
    conn.execute(SCHEMA)
    query = query_for(messages)
    key = hashlib.sha1(query.encode()).hexdigest()
    hit = conn.execute("SELECT query, summary, sources, model FROM web_cache WHERE key = %s", (key,)).fetchone()
    if hit:
        return dict(hit) | {"cached": True}
    found = _search(query)
    conn.execute("INSERT INTO web_cache (key, query, summary, sources, model) VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                 (key, query, found["summary"], Jsonb(found["sources"]), found["model"]))
    return {"query": query} | found | {"cached": False}


def _search(query: str) -> dict:
    from google import genai
    from google.genai import errors, types as T

    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise Unavailable("no GEMINI_API_KEY in .env")
    client = genai.Client(api_key=key, http_options=T.HttpOptions(timeout=TIMEOUT_MS, retry_options=T.HttpRetryOptions(attempts=1)))
    config = T.GenerateContentConfig(
        tools=[T.Tool(google_search=T.GoogleSearch())],
        system_instruction="Summarise what you find online in at most 120 words: likely meaning, usual causes, fixes. "
                           "Say plainly when the sources disagree or say little.")
    problems = []
    for model in MODELS:
        try:
            r = client.models.generate_content(model=model, contents=query, config=config)
        except errors.APIError as e:
            problems.append(f"{model}: {REASONS.get(e.code) or e.message}")
            continue
        except Exception as e:
            if type(e).__module__.split(".")[0] in ("httpx", "httpx2"):
                problems.append(f"{model}: no connection, or timed out")
                continue
            raise
        meta = r.candidates[0].grounding_metadata if r.candidates else None
        sources = [{"title": c.web.title, "url": c.web.uri} for c in (meta.grounding_chunks or []) if c.web] if meta else []
        if r.text:
            return {"summary": r.text.strip(), "sources": list({s["url"]: s for s in sources}.values())[:6], "model": model}
        problems.append(f"{model}: empty answer")
    raise Unavailable("; ".join(problems))
