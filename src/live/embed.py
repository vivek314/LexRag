"""Meaning-based vectors that run inside the app: no embedding API, no extra key.

Uses the small static word vectors that ship inside the MIT-licensed `wordllama`
package (256 dimensions). We read its two data files directly, which keeps start-up fast.
"""
from __future__ import annotations
import importlib.util
import os
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def _load():
    from safetensors.numpy import load_file
    from tokenizers import Tokenizer
    root = os.path.dirname(importlib.util.find_spec("wordllama").origin)
    tok = Tokenizer.from_file(os.path.join(root, "tokenizers", "l2_supercat_tokenizer_config.json"))
    getattr(tok, "no_truncation", lambda: None)()
    getattr(tok, "no_padding", lambda: None)()
    mat = load_file(os.path.join(root, "weights", "l2_supercat_256.safetensors"))["embedding.weight"]
    return tok, mat.astype(np.float32)


def embed(texts: list[str]) -> np.ndarray:
    tok, mat = _load()
    out = np.zeros((len(texts), mat.shape[1]), dtype=np.float32)
    for i, enc in enumerate(tok.encode_batch(texts, add_special_tokens=False)):
        if enc.ids:
            out[i] = mat[enc.ids].mean(axis=0)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
