"""Format 1 — pickle checkpoint (.pt-style).

Raw weights, maximum portability, zero speed advantage: the file runs anywhere
Python runs and is exactly as fast as the framework around it. A pickle is a
list of *instructions* the loader executes, which is why loading an untrusted
checkpoint can run an arbitrary payload (see pickle_payload_demo.py), and why
you still need the model source code and a tokenizer alongside the file.
"""

import pickle
from typing import Dict, Tuple

import numpy as np


def save(path: str, params: Dict[str, np.ndarray], config: Dict,
         vocab, chat_template: str) -> None:
    with open(path, "wb") as fh:
        pickle.dump({"params": params, "config": config,
                     "vocab": vocab, "chat_template": chat_template}, fh)


def load(path: str) -> Tuple[Dict[str, np.ndarray], Dict, list, str]:
    # NOTE: only ever unpickle files you created yourself.
    with open(path, "rb") as fh:
        blob = pickle.load(fh)
    return blob["params"], blob["config"], blob["vocab"], blob["chat_template"]
