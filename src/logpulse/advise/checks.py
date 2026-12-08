"""The Skeptic: code that drops any claim the evidence does not support.

It checks that citations exist and that every number, time and component name in a claim appears in
the cited tool results. It cannot judge wording or logic, so a claim that passes is traceable, not
proven true.
"""
from __future__ import annotations

import json
import re

UUID = r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
SHORT_ID = r"(?=[0-9]*[a-f])(?=[a-f]*[0-9])[0-9a-f]{8}"                 # the first part of a UUID, as people write it
TOKEN = re.compile(rf"\b(?:{UUID}|{SHORT_ID})\b|" r"\bR\d\d(?:-[A-Z0-9:]+)*|\b[A-Z]-\d{4}\b|\d+(?:[.,:]\d+)*")
NUMBER = re.compile(r"\d+(\.\d+)?")


def tokens(text: str) -> set[str]:
    """Numbers and names, in one spelling: 1,200 = 1200, 80.0 = 80, 0.80 = 0.8."""
    out = set()
    for t in TOKEN.findall(text):
        t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t).rstrip(":-")
        out.add(str(float(t)) if NUMBER.fullmatch(t) else t)
    return out


def supported(t: str, have: set[str], known: str) -> bool:
    if t in have or (t.startswith("R") and t in known):           # names may be shortened to their rack or midplane
        return True
    if re.fullmatch(SHORT_ID, t):
        return any(h.startswith(t + "-") for h in have)
    if ":" in t:
        return any(h.startswith(t + ":") for h in have)           # 16:40 for 16:40:11
    if not NUMBER.fullmatch(t):
        return False
    digits = len(t.split(".")[1].rstrip("0"))                     # 81.64 may be written 81.6 or 82
    return any(round(float(h), digits) == float(t) and float(h) >= 1 for h in have if NUMBER.fullmatch(h))


def verify(claims: list[dict], evidence: dict[str, dict], names: set[str] = frozenset()) -> tuple[list[dict], list[dict]]:
    """Returns (kept, dropped); dropped claims carry the reason. `names`: components of the log."""
    kept, dropped = [], []
    names = {n for n in names if len(n) > 3 and re.search(r"[\d_.-]", n)}     # "db" or "log" are also ordinary words
    for c in claims:
        cited = c["citations"]
        unknown = [i for i in cited if i not in evidence]
        known = " ".join(json.dumps(evidence[i]) for i in cited if i in evidence)
        have = tokens(known)
        have |= {str(round(float(t) * 100, 6)) for t in have if re.fullmatch(r"0\.\d+|1\.0", t)}       # 0.73 may be written 73%
        said = re.sub(r"(?<![\w-])E\d{1,3}(?![\w-])", lambda m: " " if m[0] in cited else m[0], c["text"])
        missing = [t for t in tokens(said) if not supported(t, have, known)]
        missing += [n for n in names if re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", said) and n not in known]
        weak = any(str(evidence[i]["result"].get("match", "")).startswith("weak") for i in cited if i in evidence)
        tools = {evidence[i]["tool"] for i in cited if i in evidence}
        reason = ("cites nothing" if not cited else f"unknown evidence: {', '.join(unknown)}" if unknown else
                  f"not in the cited evidence: {', '.join(sorted(set(missing)))}" if missing else
                  "a next step must come from suggest_actions" if c["kind"] == "next_step" and "suggest_actions" not in tools else
                  "an early warning must come from check_limit, find_new_messages or find_stuck_operations" if c["kind"] == "early_warning" and not tools & {"check_limit", "find_new_messages", "find_stuck_operations"} else
                  "the matches with earlier incidents are weak: say 'weak', and do not call them the same kind of problem" if weak and "weak" not in said.lower() else None)
        (dropped if reason else kept).append(c | ({"reason": reason} if reason else {}))
    return kept, dropped
