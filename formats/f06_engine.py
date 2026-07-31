"""Format 6 — a compiled engine (TensorRT-style).

A compiler like TensorRT settles *everything* at build time: shapes are
frozen, kernels are chosen by measuring on the machine doing the build, and
the result is tied to the exact hardware it compiled for — which is why a real
engine refuses to load on a different GPU architecture. This module does the
same in miniature: `build_engine` bakes shapes, pre-reshapes weights for its
chosen kernel, times two kernel strategies and picks the winner, and stamps
the engine with a hardware fingerprint. `load_engine` refuses a fingerprint
mismatch (demonstrable via `simulate_hardware`).

The real thing: https://github.com/NVIDIA/TensorRT-LLM
"""

import json
import os
import platform
import time
from typing import Dict, Optional

import numpy as np

from . import f02_safetensors as st


class EngineMismatchError(RuntimeError):
    pass


def current_fingerprint() -> Dict[str, str]:
    return {"system": platform.system(), "machine": platform.machine(),
            "precision": "float32"}


def _time_kernel(fn, *args, reps: int = 5) -> float:
    fn(*args)  # warm up
    t0 = time.perf_counter()
    for _ in range(reps):
        fn(*args)
    return (time.perf_counter() - t0) / reps


def build_engine(engine_dir: str, params: Dict[str, np.ndarray], config: Dict,
                 vocab) -> str:
    os.makedirs(engine_dir, exist_ok=True)
    C, d = config["context"], config["d_embed"]
    H = config["d_hidden"]

    # Build-time specialization: pre-reshape w1 into per-position slices so the
    # runtime never materializes the concatenated input.
    w1_pos = np.ascontiguousarray(
        params["w1"].reshape(C, d, H), dtype=np.float32)

    # Kernel autotuning on the build machine.
    E = np.random.default_rng(0).normal(size=(8, C, d)).astype(np.float32)

    def kernel_concat(E_):
        return np.tanh(E_.reshape(E_.shape[0], -1) @ params["w1"] + params["b1"])

    def kernel_per_position(E_):
        return np.tanh(np.einsum("bcd,cdh->bh", E_, w1_pos) + params["b1"])

    chosen = ("per_position"
              if _time_kernel(kernel_per_position, E) < _time_kernel(kernel_concat, E)
              else "concat")

    st.save(os.path.join(engine_dir, "weights.bin"),
            {"emb": params["emb"], "w1_pos": w1_pos, "b1": params["b1"],
             "w2": params["w2"], "b2": params["b2"]})
    with open(os.path.join(engine_dir, "engine.json"), "w", encoding="utf-8") as fh:
        json.dump({"fingerprint": current_fingerprint(), "kernel": chosen,
                   "config": config, "vocab": list(vocab)}, fh, indent=1)
    return chosen


class Engine:
    def __init__(self, engine_dir: str,
                 simulate_hardware: Optional[Dict[str, str]] = None):
        with open(os.path.join(engine_dir, "engine.json"), encoding="utf-8") as fh:
            meta = json.load(fh)
        fp_here = simulate_hardware or current_fingerprint()
        if meta["fingerprint"] != fp_here:
            raise EngineMismatchError(
                f"engine built for {meta['fingerprint']} cannot load on {fp_here}; "
                "rebuild the engine on this hardware")
        self.meta = meta
        self.weights, _ = st.load(os.path.join(engine_dir, "weights.bin"))

    def generate(self, prompt: str, n: int = 120, temperature: float = 0.8,
                 seed: int = 0) -> str:
        w = self.weights
        meta = self.meta
        vocab, context = meta["vocab"], meta["config"]["context"]
        stoi = {ch: i for i, ch in enumerate(vocab)}
        fallback = stoi.get(" ", 0)
        rng = np.random.default_rng(seed)
        ids = [stoi.get(ch, fallback) for ch in prompt.lower()]
        ctx = ([fallback] * context + ids)[-context:]
        out = list(ids)
        per_position = meta["kernel"] == "per_position"
        for _ in range(n):
            E = w["emb"][np.asarray([ctx])]
            if per_position:
                h = np.tanh(np.einsum("bcd,cdh->bh", E, w["w1_pos"]) + w["b1"])
            else:
                C, d, H = w["w1_pos"].shape
                h = np.tanh(E.reshape(1, -1) @ w["w1_pos"].reshape(C * d, H) + w["b1"])
            z = (h @ w["w2"] + w["b2"])[0] / max(temperature, 1e-4)
            z = z - z.max()
            p = np.exp(z)
            p /= p.sum()
            nxt = int(rng.choice(len(p), p=p))
            out.append(nxt)
            ctx = ctx[1:] + [nxt]
        return "".join(vocab[i] for i in out)
