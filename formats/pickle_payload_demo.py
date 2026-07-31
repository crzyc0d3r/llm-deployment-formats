"""Why loading an untrusted pickle checkpoint is dangerous — shown safely.

A pickle is not data; it is a program for the unpickler. Any class can define
``__reduce__`` and have the *load* step call a function of its choosing. The
payload below is deliberately harmless (it prints one line), but a hostile
checkpoint could put anything there — which is exactly why safetensors holds
plain numbers instead of instructions.

Run: python -m formats.pickle_payload_demo
"""

import os
import pickle
import tempfile

import numpy as np

from . import f02_safetensors as st


class LoadTimeSideEffect:
    def __reduce__(self):
        return (print, ("  [!] side effect: this line was executed by pickle.load() "
                        "itself, before any model code ran",))


def main() -> None:
    weights = {"w": np.arange(6, dtype=np.float32).reshape(2, 3)}
    with tempfile.TemporaryDirectory() as tmp:
        pkl = os.path.join(tmp, "checkpoint.pkl")
        sft = os.path.join(tmp, "checkpoint.safetensors")

        with open(pkl, "wb") as fh:
            pickle.dump({"payload": LoadTimeSideEffect(), "weights": weights}, fh)
        st.save(sft, weights)

        print("loading the pickle checkpoint:")
        with open(pkl, "rb") as fh:
            pickle.load(fh)

        print("loading the safetensors checkpoint:")
        tensors, _ = st.load(sft)
        print(f"  [ok] nothing executed; got plain tensors: "
              f"{[(k, v.shape) for k, v in tensors.items()]}")


if __name__ == "__main__":
    main()
