"""Format 5 — a unified-memory build (MLX-style).

On Apple silicon the CPU and GPU share one physical pool of memory, and MLX
exploits that: it decides where weights live so they are never copied between
processors. This module simulates the layout half of that idea portably: all
tensors are packed into a single pool file, the pool is memory-mapped once,
and both the "cpu" and "gpu" views are aligned slices of the *same* mapping —
`np.shares_memory` proves no tensor was ever copied. The speed half (Metal
kernels) obviously needs the real thing: https://github.com/ml-explore/mlx
"""

import json
from typing import Dict

import numpy as np

ALIGN = 64


def export(pool_path: str, header_path: str, params: Dict[str, np.ndarray],
           config: Dict, vocab) -> None:
    header = {"config": config, "vocab": list(vocab), "tensors": {}}
    offset = 0
    blobs = []
    for name in sorted(params):
        t = np.ascontiguousarray(params[name], dtype=np.float32)
        pad = (-offset) % ALIGN
        offset += pad
        blobs.append((pad, t.tobytes()))
        header["tensors"][name] = {"offset": offset, "shape": list(t.shape)}
        offset += t.nbytes
    with open(pool_path, "wb") as fh:
        for pad, blob in blobs:
            fh.write(b"\x00" * pad)
            fh.write(blob)
    with open(header_path, "w", encoding="utf-8") as fh:
        json.dump(header, fh, indent=1)


class UnifiedMemoryModel:
    def __init__(self, pool_path: str, header_path: str):
        with open(header_path, encoding="utf-8") as fh:
            header = json.load(fh)
        self.config = header["config"]
        self.vocab = header["vocab"]
        self.pool = np.memmap(pool_path, dtype=np.uint8, mode="r")
        views: Dict[str, np.ndarray] = {}
        for name, info in header["tensors"].items():
            count = int(np.prod(info["shape"]))
            views[name] = np.frombuffer(self.pool, dtype=np.float32, count=count,
                                        offset=info["offset"]).reshape(info["shape"])
        # Two processors, one memory: identical views over one mapping.
        self.cpu = views
        self.gpu = views

    def zero_copy_proof(self) -> bool:
        return all(np.shares_memory(self.cpu[k], self.gpu[k]) and
                   not self.cpu[k].flags["OWNDATA"] for k in self.cpu)

    def generate(self, prompt: str, n: int = 120, temperature: float = 0.8,
                 seed: int = 0) -> str:
        p, vocab, context = self.cpu, self.vocab, self.config["context"]
        stoi = {ch: i for i, ch in enumerate(vocab)}
        fallback = stoi.get(" ", 0)
        rng = np.random.default_rng(seed)
        ids = [stoi.get(ch, fallback) for ch in prompt.lower()]
        ctx = ([fallback] * context + ids)[-context:]
        out = list(ids)
        for _ in range(n):
            x = p["emb"][np.asarray([ctx])].reshape(1, -1)
            h = np.tanh(x @ p["w1"] + p["b1"])
            z = (h @ p["w2"] + p["b2"])[0] / max(temperature, 1e-4)
            z = z - z.max()
            pr = np.exp(z)
            pr /= pr.sum()
            nxt = int(rng.choice(len(pr), p=pr))
            out.append(nxt)
            ctx = ctx[1:] + [nxt]
        return "".join(vocab[i] for i in out)
