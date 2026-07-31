"""Format 4 — an ONNX-style interchange graph.

ONNX's contract: fix the *operations and the order they run in* at export
time, but leave the *hardware* open — the runtime picks an execution provider
(CPU, CUDA, NPU) when the file loads. This module exports the model as an
explicit operator graph (gather -> flatten -> matmul -> add -> tanh -> matmul
-> add) with initializers, and a tiny InferenceSession that selects the first
available execution provider from a priority list; the fused provider
pattern-matches matmul+add pairs into single gemm kernels at session-build
time, exactly the kind of choice a real runtime makes per device.

The real thing: https://onnx.ai and https://onnxruntime.ai
"""

import json
from typing import Dict, List

import numpy as np

from . import f02_safetensors as st


def export(graph_path: str, weights_path: str, params: Dict[str, np.ndarray],
           config: Dict, vocab) -> None:
    graph = {
        "ir": "tinylm-graph/1",
        "inputs": ["ids"],
        "outputs": ["logits"],
        "metadata": {"config": config, "vocab": list(vocab)},
        "nodes": [
            {"op": "gather",  "inputs": ["emb", "ids"],   "output": "x0"},
            {"op": "flatten", "inputs": ["x0"],           "output": "x1"},
            {"op": "matmul",  "inputs": ["x1", "w1"],     "output": "x2"},
            {"op": "add",     "inputs": ["x2", "b1"],     "output": "x3"},
            {"op": "tanh",    "inputs": ["x3"],           "output": "x4"},
            {"op": "matmul",  "inputs": ["x4", "w2"],     "output": "x5"},
            {"op": "add",     "inputs": ["x5", "b2"],     "output": "logits"},
        ],
    }
    with open(graph_path, "w", encoding="utf-8") as fh:
        json.dump(graph, fh, indent=1)
    st.save(weights_path, params, metadata={"role": "onnx-style initializers"})


class CPUExecutionProvider:
    name = "CPUExecutionProvider"
    fuses = False
    kernels = {
        "gather":  lambda W, I: W[I],
        "flatten": lambda A: A.reshape(A.shape[0], -1),
        "matmul":  lambda A, B: A @ B,
        "add":     lambda A, b: A + b,
        "tanh":    np.tanh,
    }


class FusedCPUExecutionProvider(CPUExecutionProvider):
    name = "FusedCPUExecutionProvider"
    fuses = True
    kernels = dict(CPUExecutionProvider.kernels)
    kernels["gemm"] = lambda A, B, b: A @ B + b


PROVIDERS = {p.name: p for p in (FusedCPUExecutionProvider, CPUExecutionProvider)}


class InferenceSession:
    def __init__(self, graph_path: str, weights_path: str,
                 providers: List[str] = None):
        with open(graph_path, encoding="utf-8") as fh:
            self.graph = json.load(fh)
        self.initializers, _ = st.load(weights_path)
        wanted = providers or ["FusedCPUExecutionProvider", "CPUExecutionProvider"]
        chosen = next((PROVIDERS[n] for n in wanted if n in PROVIDERS), None)
        if chosen is None:
            raise RuntimeError(f"no available provider among {wanted}")
        self.provider = chosen
        self.plan = self._build_plan(self.graph["nodes"])

    def _build_plan(self, nodes: List[Dict]) -> List[Dict]:
        if not self.provider.fuses:
            return nodes
        plan, i = [], 0
        while i < len(nodes):
            node, nxt = nodes[i], nodes[i + 1] if i + 1 < len(nodes) else None
            if (nxt and node["op"] == "matmul" and nxt["op"] == "add"
                    and nxt["inputs"][0] == node["output"]):
                plan.append({"op": "gemm",
                             "inputs": [*node["inputs"], nxt["inputs"][1]],
                             "output": nxt["output"]})
                i += 2
            else:
                plan.append(node)
                i += 1
        return plan

    def run(self, ids: np.ndarray) -> np.ndarray:
        env: Dict[str, np.ndarray] = dict(self.initializers)
        env["ids"] = np.asarray(ids, dtype=np.int64)
        for node in self.plan:
            kernel = self.provider.kernels[node["op"]]
            env[node["output"]] = kernel(*(env[name] for name in node["inputs"]))
        return env[self.graph["outputs"][0]]

    def generate(self, prompt: str, n: int = 120, temperature: float = 0.8,
                 seed: int = 0) -> str:
        meta = self.graph["metadata"]
        vocab, context = meta["vocab"], meta["config"]["context"]
        stoi = {ch: i for i, ch in enumerate(vocab)}
        fallback = stoi.get(" ", 0)
        rng = np.random.default_rng(seed)
        ids = [stoi.get(ch, fallback) for ch in prompt.lower()]
        ctx = ([fallback] * context + ids)[-context:]
        out = list(ids)
        for _ in range(n):
            z = self.run([ctx])[0] / max(temperature, 1e-4)
            z = z - z.max()
            p = np.exp(z)
            p /= p.sum()
            nxt = int(rng.choice(len(p), p=p))
            out.append(nxt)
            ctx = ctx[1:] + [nxt]
        return "".join(vocab[i] for i in out)
