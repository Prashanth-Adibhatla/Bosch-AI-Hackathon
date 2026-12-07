"""Evidence with IDs, and the Skeptic: code that drops any claim the evidence does not support.

It checks that citations exist and that every number and node name in a claim appears in the cited
evidence. It cannot judge wording or logic, so a claim that passes is traceable, not proven true.
"""
from __future__ import annotations

import json
import re

from .rules import suggest

TOKEN = re.compile(r"\bR\d\d(?:-[A-Z0-9:]+)*|\b[A-Z]-\d{4}\b|\d+(?:[.,:]\d+)*")


def incident_evidence(incident: dict, neighbours: list[dict], risk: dict, history: dict[str, dict]) -> dict[str, str]:
    """ID -> text. L: log lines, T: message types, M: measurements, P: past incidents, R: risk, N: next steps."""
    ev = {f"L{i}": f"{s['ts']} {s['node']} {s['level']} {s['text'][:300]} (line {s['line_no']})"
          for i, s in enumerate(incident["sample_lines"], 1)}
    ev |= {f"T{i}": f"{t['template'][:300]} | seen {t['count']} times, expected {t['expected']}"
           for i, t in enumerate(incident["top_templates"], 1)}
    keys = ("anomaly_id", "window_start", "window_end", "first_component", "n_components", "detectors_fired",
            "peak_error_z", "peak_volume_z", "error_lines")
    ev["M1"] = json.dumps({k: incident[k] for k in keys} | {
        "components": incident["components"][:10], "new_message_types": len(incident["new_templates"]),
        "rare_message_types": len(incident["rare_templates"])})
    ev |= past_evidence(neighbours[:5], history)
    ev["R1"] = json.dumps(risk)
    ev |= {f"N{i}": json.dumps(s) for i, s in enumerate(suggest(incident), 1)}
    return ev


def past_evidence(neighbours: list[dict], history: dict[str, dict]) -> dict[str, str]:
    out = {}
    for i, n in enumerate(neighbours, 1):
        r = history[n["anomaly_id"]]
        out[f"P{i}"] = json.dumps(n | {
            "minutes_to_failure": r["minutes_to_failure"], "when": r["incident"]["window_start"],
            "component": r["incident"]["first_component"], "line": r["incident"]["sample_lines"][0]["text"][:200]})
    return out


def tokens(text: str) -> set[str]:
    """Numbers and names, in one spelling: 1,200 = 1200, 80.0 = 80, 0.80 = 0.8."""
    out = set()
    for t in TOKEN.findall(text):
        t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
        out.add(str(float(t)) if re.fullmatch(r"\d+(\.\d+)?", t) else t)
    return out


def verify(claims: list[dict], evidence: dict[str, str]) -> tuple[list[dict], list[dict]]:
    """Returns (kept, dropped); dropped claims carry the reason."""
    kept, dropped = [], []
    for c in claims:
        cited = c["citations"]
        unknown = [i for i in cited if i not in evidence]
        known = " ".join(evidence[i] for i in cited if i in evidence)
        have = tokens(known)
        have |= {str(round(float(t) * 100, 6)) for t in have if re.fullmatch(r"0\.\d+|1\.0", t)}   # 0.73 may be written 73%
        # Evidence IDs inside a sentence are references, not facts; names may be shortened to their rack or midplane.
        said = tokens(re.sub(r"(?<![\w-])[LTMPRN]\d{1,2}(?![\w-])", lambda m: " " if m[0] in cited else m[0], c["text"]))
        missing = [t for t in said if t not in have and not (t.startswith("R") and t in known)]
        reason = ("cites nothing" if not cited else f"unknown evidence {unknown}" if unknown else
                  f"not in the cited evidence: {sorted(missing)}" if missing else
                  "next step does not come from the rule table" if c["kind"] == "next_step" and not any(i[0] == "N" for i in cited) else None)
        (dropped if reason else kept).append(c | ({"reason": reason} if reason else {}))
    return kept, dropped
