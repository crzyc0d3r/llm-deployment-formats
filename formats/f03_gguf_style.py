"""Format 3 — a GGUF-style single-file bundle.

The point of GGUF (llama.cpp's format) is that one file carries *everything* —
weights, tokenizer, chat template, hyperparameters — so a machine with no ML
framework and no model source code can still run the model. This module is a
minimal container built on the same principle (magic, version, JSON metadata
block, aligned tensor section) plus a self-contained `generate()` that
reconstructs the whole model from the file alone: note that it imports nothing
from the `model/` package.

The real thing: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
and https://github.com/ggerganov/llama.cpp
"""

import json
import struct
from typing import Dict, Tuple

import numpy as np

MAGIC = b"TLMB"          # tiny language-model bundle
VERSION = 1
ALIGN = 32


def save(path: str, params: Dict[str, np.ndarray], config: Dict,
         vocab, chat_template: str) -> None:
    order = sorted(params)
    meta = {"version": VERSION, "config": config, "vocab": list(vocab),
            "chat_template": chat_template,
            "tensors": {name: {"dtype": "F32", "shape": list(params[name].shape)}
                        for name in order},
            "tensor_order": order}
    mjson = json.dumps(meta).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(MAGIC)
        fh.write(struct.pack("<I", VERSION))
        fh.write(struct.pack("<Q", len(mjson)))
        fh.write(mjson)
        for name in order:
            pad = (-fh.tell()) % ALIGN
            fh.write(b"\x00" * pad)
            fh.write(np.ascontiguousarray(params[name], dtype=np.float32).tobytes())


def load(path: str) -> Tuple[Dict[str, np.ndarray], Dict, list, str]:
    with open(path, "rb") as fh:
        if fh.read(4) != MAGIC:
            raise ValueError("not a TLMB bundle")
        (version,) = struct.unpack("<I", fh.read(4))
        if version != VERSION:
            raise ValueError(f"unsupported bundle version {version}")
        (mlen,) = struct.unpack("<Q", fh.read(8))
        meta = json.loads(fh.read(mlen).decode("utf-8"))
        params: Dict[str, np.ndarray] = {}
        for name in meta["tensor_order"]:
            pad = (-fh.tell()) % ALIGN
            fh.seek(pad, 1)
            shape = meta["tensors"][name]["shape"]
            count = int(np.prod(shape))
            params[name] = np.frombuffer(fh.read(count * 4),
                                         dtype=np.float32).reshape(shape)
    return params, meta["config"], meta["vocab"], meta["chat_template"]


def generate(path: str, prompt: str, n: int = 120, temperature: float = 0.8,
             seed: int = 0) -> str:
    """Run the model straight from the bundle — no model source code needed."""
    params, config, vocab, _template = load(path)
    stoi = {ch: i for i, ch in enumerate(vocab)}
    fallback = stoi.get(" ", 0)
    context = config["context"]
    rng = np.random.default_rng(seed)

    def logits(ctx_ids):
        x = params["emb"][np.asarray([ctx_ids])].reshape(1, -1)
        h = np.tanh(x @ params["w1"] + params["b1"])
        return (h @ params["w2"] + params["b2"])[0]

    ids = [stoi.get(ch, fallback) for ch in prompt.lower()]
    ctx = ([fallback] * context + ids)[-context:]
    out = list(ids)
    for _ in range(n):
        z = logits(ctx) / max(temperature, 1e-4)
        z = z - z.max()
        p = np.exp(z)
        p /= p.sum()
        nxt = int(rng.choice(len(p), p=p))
        out.append(nxt)
        ctx = ctx[1:] + [nxt]
    return "".join(vocab[i] for i in out)
