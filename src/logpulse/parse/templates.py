"""Template mining: turns free-text messages into stable event templates (drain3).

IDs are assigned online, in log order, so the ID of a line depends only on that
line and earlier ones. "First time we saw this template" is therefore a fair
early-warning signal. Only the template *text* is finalised at the end.
"""
from __future__ import annotations

import logging
import re

from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

WILDCARD = "<*>"
EMPTY_TEMPLATE = "<EMPTY MESSAGE>"

# Order matters: specific patterns before generic numbers.
_MASKS = [
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b",  # UUID
    r"\b\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(?:\.\d+)?\b",  # timestamp
    r"\b(?:[0-9A-Fa-f]{2}:){5,}[0-9A-Fa-f]{2}\b",  # MAC / hardware ID
    r"\bR\d\d(?:-M\d)?(?:-[A-Za-z0-9]+)*(?::J\d+-U\d+)?\b",  # Blue Gene location
    r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?(?:/\d+)?(?:,\d{1,3}(?:\.\d{1,3}){3})*",  # IP, port, or list of IPs
    r"\b0x[0-9a-fA-F]+\b",
    r"\b[0-9a-fA-F]{8,}\b",  # bare hex
    r"(?<![\w.<])/(?:[\w.+-]+/)+[\w.+-]*(?:\?[^\s\"]*)?",  # path, optional URL query
    r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?(?=MB\b|GB\b|[^A-Za-z0-9_]|$)",  # number
]
_MASK_RE = re.compile("|".join(f"(?:{m})" for m in _MASKS))
_WS_RE = re.compile(r"\s+")
# Drain compares words, not meaning. Messages that differ in one of these words say
# different things and must never share a template.
_MEANING_RE = re.compile(
    r"\b(uncorrectable|correctable|corrected|failed|successful(?:ly)?|normally|abnormally|enabled?|disabled?|"
    r"started|restarted|stopped|spawned|destroyed|spawning|deleting|paused|resumed)\b", re.I)


def normalise(message: str) -> str:
    return _WS_RE.sub(" ", message).strip()


def meaning(message: str) -> str:
    """Marker token for the meaning-changing words in a message, or an empty string."""
    words = sorted({w.lower() for w in _MEANING_RE.findall(message)})
    return "@" + "+".join(words) + " " if words else ""


def mask(message: str) -> str:
    return _MASK_RE.sub(WILDCARD, message)


class TemplateExtractor:
    def __init__(self, sim_th: float = 0.5, depth: int = 4):
        logging.getLogger("drain3").setLevel(logging.WARNING)
        cfg = TemplateMinerConfig()
        cfg.drain_sim_th = sim_th
        cfg.drain_depth = depth
        cfg.drain_max_children = 100
        cfg.profiling_enabled = False
        self._miner = TemplateMiner(config=cfg)
        # Identical masked messages always map to the same template.
        self._cache: dict[str, int] = {"": 0}
        self._param_re: dict[int, re.Pattern] = {}

    def add(self, message: str) -> int:
        """Learn from one normalised message and return its integer template ID."""
        key = mask(message)
        tid = self._cache.get(key)
        if tid is None:
            # As first word, the marker sends each meaning down its own branch of Drain's tree.
            tid = self._miner.add_log_message(meaning(key) + key)["cluster_id"]
            self._cache[key] = tid
        return tid

    def texts(self) -> dict[int, str]:
        out = {c.cluster_id: re.sub(r"^@\S+ ", "", c.get_template()) for c in self._miner.drain.clusters}
        out[0] = EMPTY_TEMPLATE
        return out

    def params(self, message: str, tid: int, texts: dict[int, str]) -> list[str]:
        """Variable parts of a message. Call only after all lines were added."""
        if tid == 0:
            return []
        rx = self._param_re.get(tid)
        if rx is None:
            parts = [re.escape(p) for p in texts[tid].split(WILDCARD)]
            rx = self._param_re[tid] = re.compile("(.*?)".join(parts), re.S)
        m = rx.fullmatch(message)
        return list(m.groups()) if m else []


def template_name(tid: int) -> str:
    return f"E{tid}"
