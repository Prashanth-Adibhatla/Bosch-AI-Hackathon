"""Links messages of a new BGL log to the templates the parser already knows."""
from __future__ import annotations

import re

import pandas as pd

from .pipeline import PROCESSED, ROOT
from .templates import EMPTY_TEMPLATE, WILDCARD, mask, meaning


def known_messages() -> dict[str, str]:
    """Masked message -> template ID, exactly as the parser assigned them. Built once, then cached."""
    path, source = ROOT / "models" / "bgl_masked_messages.parquet", PROCESSED / "bgl_events.parquet"
    if not path.exists() or (source.exists() and path.stat().st_mtime < source.stat().st_mtime):
        d = pd.read_parquet(source, columns=["message", "template_id"]).drop_duplicates("message")
        d["key"] = d.message.map(mask)
        path.parent.mkdir(exist_ok=True)
        d.drop_duplicates("key")[["key", "template_id"]].astype(str).to_parquet(path, index=False)
    d = pd.read_parquet(path)
    return dict(zip(d.key.where(d.key != "", EMPTY_TEMPLATE), d.template_id))


class TemplateIndex:
    """Finds the known template of a message. Unknown messages get new IDs (N1, N2, ...)."""

    def __init__(self, texts: dict[str, str], known: dict[str, str]):
        self.exact = known
        ranked = sorted(texts.items(), key=lambda x: (x[1].count(WILDCARD), -len(x[1])))      # most specific first
        # A wildcard stands for one word, as in Drain, and a template without any word of its own matches nothing new.
        self.patterns = [(i, meaning(t), re.compile(r"\S*?".join(map(re.escape, t.split(WILDCARD)))))
                         for i, t in ranked if re.search("[A-Za-z]{2}", t.replace(WILDCARD, ""))]
        self.cache: dict[str, str] = {}

    def find(self, message: str, new: dict[str, str]) -> str:
        key = mask(message) or EMPTY_TEMPLATE
        if key not in self.cache:
            m = meaning(key)
            hit = self.exact.get(key) or next((i for i, mm, rx in self.patterns if mm == m and rx.fullmatch(key)), None)
            if hit is None:
                return new.setdefault(key, f"N{len(new) + 1}")
            self.cache[key] = hit
        return self.cache[key]
