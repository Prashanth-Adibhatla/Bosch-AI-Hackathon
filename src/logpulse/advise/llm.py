"""One Gemini turn: the model reads the conversation and answers with the tools it wants to call."""
from __future__ import annotations

import os
import time

# Tried in order, starting with the one that answered last. The free tier is often overloaded.
MODELS = os.environ.get("LOGPULSE_MODEL", "gemini-3.5-flash-lite,gemini-3.6-flash,gemini-3.8-flash,gemini-3.1-flash-lite").split(",")
TIMEOUT_MS = 20_000
REST_S = 120                                                  # a model that just failed is tried last for this long
_failed: dict[str, float] = {}
REASONS = {401: "the API key was rejected", 403: "the API key may not use this model", 404: "model not found", 503: "overloaded", 504: "timed out",
           429: "the free quota is used up for now"}


class Unavailable(Exception):
    """No usable LLM answer; the agents then follow a fixed plan."""


def turn(system: str, talk: list[dict], tools: list[dict], allowed: list[str], prefer: str | None = None) -> dict:
    """`talk` items: {"user": text}, {"model": raw reply}, {"results": [{"name", "id", "response"}]}.

    Returns {"raw", "calls": [{"name", "args", "id"}], "model"}. The model must call at least one tool.
    """
    problems = []
    for model in sorted(MODELS, key=lambda m: (time.time() - _failed.get(m, 0) < REST_S, m != prefer)):
        try:
            return _turn(model, system, talk, tools, allowed)
        except Unavailable as e:
            _failed[model] = time.time()
            problems.append(f"{model}: {e}")
    raise Unavailable("; ".join(problems))


def _turn(model, system, talk, tools, allowed) -> dict:
    try:
        from dotenv import load_dotenv
        from google import genai
        from google.genai import errors, types as T
    except ImportError as e:
        raise Unavailable(f"{e.name} is not installed") from e
    from logpulse.parse.pipeline import ROOT

    load_dotenv(ROOT / ".env")
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise Unavailable("no GEMINI_API_KEY in .env")
    contents = []
    for m in talk:
        if "user" in m:
            contents.append(T.Content(role="user", parts=[T.Part(text=m["user"])]))
        elif "model" in m:
            contents.append(m["model"])                      # unchanged: it carries the model's thought signatures
        else:
            contents.append(T.Content(role="user", parts=[T.Part(function_response=T.FunctionResponse(**r)) for r in m["results"]]))
    config = T.GenerateContentConfig(
        system_instruction=system, tools=[T.Tool(function_declarations=[T.FunctionDeclaration(**t) for t in tools])],
        tool_config=T.ToolConfig(function_calling_config=T.FunctionCallingConfig(mode="ANY", allowed_function_names=allowed)),
        automatic_function_calling=T.AutomaticFunctionCallingConfig(disable=True))
    client = genai.Client(api_key=key, http_options=T.HttpOptions(timeout=TIMEOUT_MS, retry_options=T.HttpRetryOptions(attempts=1)))
    try:
        r = client.models.generate_content(model=model, contents=contents, config=config)
    except errors.APIError as e:
        raise Unavailable(REASONS.get(e.code) or f"Gemini error {e.code}: {e.message}") from e
    except Exception as e:
        if type(e).__module__.split(".")[0] in ("httpx", "httpx2"):      # the SDK passes network errors through
            raise Unavailable("no connection, or timed out") from e
        raise
    calls = [{"name": c.name, "args": dict(c.args or {}), "id": c.id} for c in r.function_calls or []]
    if not calls:
        raise Unavailable("the model chose no tool")
    return {"raw": r.candidates[0].content, "calls": calls, "model": model}
