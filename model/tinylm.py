"""A tiny fixed-context character language model in pure NumPy.

Architecture: embedding -> concat(context) -> tanh MLP -> softmax over vocab.
Small enough to train in seconds on CPU, real enough to have weights worth
shipping in six different deployment formats.
"""

from typing import Dict, List

import numpy as np


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class TinyLM:
    def __init__(self, vocab_size: int, context: int = 4, d_embed: int = 16,
                 d_hidden: int = 64, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.context = context
        self.vocab_size = vocab_size
        self.d_embed = d_embed
        self.d_hidden = d_hidden
        self.params: Dict[str, np.ndarray] = {
            "emb": rng.normal(0, 0.08, (vocab_size, d_embed)).astype(np.float32),
            "w1": rng.normal(0, 0.08, (context * d_embed, d_hidden)).astype(np.float32),
            "b1": np.zeros(d_hidden, np.float32),
            "w2": rng.normal(0, 0.08, (d_hidden, vocab_size)).astype(np.float32),
            "b2": np.zeros(vocab_size, np.float32),
        }

    # ------------------------------------------------------------------ config
    def config(self) -> Dict:
        return {"architecture": "tinylm-mlp", "context": self.context,
                "d_embed": self.d_embed, "d_hidden": self.d_hidden,
                "vocab_size": self.vocab_size}

    @classmethod
    def from_state(cls, params: Dict[str, np.ndarray], config: Dict) -> "TinyLM":
        m = cls(config["vocab_size"], config["context"], config["d_embed"],
                config["d_hidden"])
        m.params = {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}
        return m

    # ----------------------------------------------------------------- forward
    def logits(self, idx: np.ndarray) -> np.ndarray:
        """idx: (B, context) int array -> (B, vocab) logits."""
        p = self.params
        x = p["emb"][idx].reshape(idx.shape[0], -1)
        h = np.tanh(x @ p["w1"] + p["b1"])
        return h @ p["w2"] + p["b2"]

    # ---------------------------------------------------------------- training
    def train_step(self, X: np.ndarray, y: np.ndarray, lr: float) -> float:
        p = self.params
        B = X.shape[0]
        E = p["emb"][X]                          # (B, C, d)
        x = E.reshape(B, -1)                     # (B, C*d)
        pre = x @ p["w1"] + p["b1"]
        h = np.tanh(pre)                         # (B, H)
        logits = h @ p["w2"] + p["b2"]           # (B, V)
        probs = softmax(logits)
        loss = float(-np.log(probs[np.arange(B), y] + 1e-9).mean())

        dlogits = probs
        dlogits[np.arange(B), y] -= 1.0
        dlogits /= B
        dw2 = h.T @ dlogits
        db2 = dlogits.sum(axis=0)
        dh = dlogits @ p["w2"].T
        dpre = dh * (1.0 - h * h)
        dw1 = x.T @ dpre
        db1 = dpre.sum(axis=0)
        dx = (dpre @ p["w1"].T).reshape(B, self.context, self.d_embed)
        demb = np.zeros_like(p["emb"])
        np.add.at(demb, X, dx)

        for name, grad in (("emb", demb), ("w1", dw1), ("b1", db1),
                           ("w2", dw2), ("b2", db2)):
            p[name] -= (lr * grad).astype(np.float32)
        return loss

    def fit(self, ids: List[int], epochs: int = 10, batch: int = 128,
            lr: float = 0.35, seed: int = 0, verbose: bool = True) -> float:
        rng = np.random.default_rng(seed)
        arr = np.asarray(ids, dtype=np.int64)
        C = self.context
        X = np.stack([arr[i:len(arr) - C + i] for i in range(C)], axis=1)
        y = arr[C:]
        X = X[: len(y)]
        loss = float("nan")
        for epoch in range(epochs):
            order = rng.permutation(len(X))
            losses = []
            for start in range(0, len(order), batch):
                sel = order[start:start + batch]
                losses.append(self.train_step(X[sel], y[sel], lr))
            loss = float(np.mean(losses))
            if verbose:
                print(f"  epoch {epoch + 1:>2}/{epochs}  loss {loss:.3f}")
        return loss

    # --------------------------------------------------------------- sampling
    def generate(self, tokenizer, prompt: str, n: int = 120,
                 temperature: float = 0.8, seed: int = 0) -> str:
        rng = np.random.default_rng(seed)
        ids = tokenizer.encode(prompt)
        pad = tokenizer.fallback
        ctx = ([pad] * self.context + ids)[-self.context:]
        out = list(ids)
        for _ in range(n):
            logits = self.logits(np.asarray([ctx], dtype=np.int64))[0]
            probs = softmax(logits / max(temperature, 1e-4))
            nxt = int(rng.choice(len(probs), p=probs))
            out.append(nxt)
            ctx = ctx[1:] + [nxt]
        return tokenizer.decode(out)
