"""Format 2 — safetensors, implemented from the published spec.

Layout: 8-byte little-endian header length, a JSON header mapping tensor name
to {dtype, shape, data_offsets}, then one contiguous byte buffer. The file
holds plain numbers laid out the way memory needs them — nothing executes on
load, and loading can be zero-copy straight off a memory map. Like pickle,
it ships only weights: model code and tokenizer still live alongside.

Spec: https://github.com/huggingface/safetensors
"""

import json
import struct
from typing import Dict, Tuple

import numpy as np

DTYPES = {"F32": np.float32}


def save(path: str, tensors: Dict[str, np.ndarray], metadata: Dict = None) -> None:
    header: Dict = {}
    blobs = []
    offset = 0
    for name in sorted(tensors):
        t = np.ascontiguousarray(tensors[name], dtype=np.float32)
        header[name] = {"dtype": "F32", "shape": list(t.shape),
                        "data_offsets": [offset, offset + t.nbytes]}
        blobs.append(t.tobytes())
        offset += t.nbytes
    if metadata:
        header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    hjson = json.dumps(header).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hjson)))
        fh.write(hjson)
        for blob in blobs:
            fh.write(blob)


def load(path: str, zero_copy: bool = True) -> Tuple[Dict[str, np.ndarray], Dict]:
    with open(path, "rb") as fh:
        hlen = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(hlen).decode("utf-8"))
    metadata = header.pop("__metadata__", {})
    tensors: Dict[str, np.ndarray] = {}
    if zero_copy:
        mm = np.memmap(path, dtype=np.uint8, mode="r")
        base = 8 + hlen
        for name, info in header.items():
            start, end = info["data_offsets"]
            dtype = DTYPES[info["dtype"]]
            count = (end - start) // dtype().itemsize
            arr = np.frombuffer(mm, dtype=dtype, count=count, offset=base + start)
            tensors[name] = arr.reshape(info["shape"])
    else:
        with open(path, "rb") as fh:
            fh.seek(8 + hlen)
            buf = fh.read()
        for name, info in header.items():
            start, end = info["data_offsets"]
            tensors[name] = np.frombuffer(buf[start:end],
                                          dtype=DTYPES[info["dtype"]]
                                          ).reshape(info["shape"]).copy()
    return tensors, metadata
