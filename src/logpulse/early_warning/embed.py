"""Text -> 384 numbers with all-MiniLM-L6-v2, run locally with ONNX (no internet, no GPU).

The model files are the ones Chroma downloads to ~/.cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx.
Set LOGPULSE_EMBED_MODEL to use another folder with model.onnx and tokenizer.json.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

FOLDER = Path(os.environ.get("LOGPULSE_EMBED_MODEL", Path.home() / ".cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx"))
MAX_TOKENS = 256
BATCH = 64


@lru_cache(1)
def _model():
    import onnxruntime
    from tokenizers import Tokenizer

    if not (FOLDER / "model.onnx").exists():
        raise FileNotFoundError(f"No embedding model in {FOLDER}. Run once: python -c \"import chromadb.utils.embedding_functions as f; "
                                f"f.ONNXMiniLM_L6_V2()(['x'])\" or set LOGPULSE_EMBED_MODEL.")
    tokenizer = Tokenizer.from_file(str(FOLDER / "tokenizer.json"))
    tokenizer.enable_truncation(MAX_TOKENS)
    tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
    session = onnxruntime.InferenceSession(str(FOLDER / "model.onnx"), providers=["CPUExecutionProvider"])
    return tokenizer, session


def embed(texts: list[str]) -> np.ndarray:
    """Unit-length vectors (mean of the token vectors), one row per text."""
    tokenizer, session = _model()
    out = []
    for i in range(0, len(texts), BATCH):
        enc = tokenizer.encode_batch(texts[i:i + BATCH])
        ids = np.array([e.ids for e in enc], np.int64)
        mask = np.array([e.attention_mask for e in enc], np.int64)
        tokens = session.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0]
        summed = (tokens * mask[..., None]).sum(1) / np.maximum(mask.sum(1, keepdims=True), 1)
        out.append(summed / np.linalg.norm(summed, axis=1, keepdims=True))
    return np.vstack(out) if out else np.zeros((0, 384), np.float32)
