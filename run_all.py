"""Train one tiny model, ship it six ways, run it back from every format.

For each deployment format this script exports the trained weights, loads
them back through that format's own runtime path, generates a sample, and
times both steps — ending with the portability-vs-specialization chart.

Run: python run_all.py
"""

import os
import shutil
import time

import numpy as np

from formats import (f01_pickle, f02_safetensors, f03_gguf_style,
                     f04_onnx_style, f05_unified_memory, f06_engine)
from model.tinylm import TinyLM
from model.tokenizer import CHAT_TEMPLATE, CharTokenizer
from train import train

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")
PROMPT = "the model "
GEN = 100


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t0) * 1000.0


def main() -> None:
    shutil.rmtree(ART, ignore_errors=True)
    os.makedirs(ART, exist_ok=True)

    print("training the base model once...")
    model, tok = train(epochs=10, verbose=False)
    params, config, vocab = model.params, model.config(), tok.vocab
    rows = []

    # 1. pickle ------------------------------------------------------------
    path = os.path.join(ART, "model.pkl")
    f01_pickle.save(path, params, config, vocab, CHAT_TEMPLATE)
    (loaded, ms_load) = timed(lambda: f01_pickle.load(path))
    m = TinyLM.from_state(loaded[0], loaded[1])
    (s1, ms_gen) = timed(lambda: m.generate(CharTokenizer(loaded[2]), PROMPT, GEN))
    rows.append(("pickle checkpoint", "model.pkl", "no", "yes",
                 "anywhere Python+framework runs", ms_load, ms_gen))

    # 2. safetensors -------------------------------------------------------
    path = os.path.join(ART, "model.safetensors")
    f02_safetensors.save(path, params, metadata=config)
    (st_loaded, ms_load) = timed(lambda: f02_safetensors.load(path))
    m = TinyLM.from_state(st_loaded[0], config)
    (s2, ms_gen) = timed(lambda: m.generate(tok, PROMPT, GEN))
    zero_copy = not any(t.flags["OWNDATA"] for t in st_loaded[0].values())
    rows.append(("safetensors (real spec)", "model.safetensors", "no", "yes",
                 "anywhere Python+framework runs", ms_load, ms_gen))

    # 3. single-file bundle (GGUF-style) -----------------------------------
    path = os.path.join(ART, "model.tlmb")
    f03_gguf_style.save(path, params, config, vocab, CHAT_TEMPLATE)
    (s3, ms_both) = timed(lambda: f03_gguf_style.generate(path, PROMPT, GEN))
    rows.append(("single-file bundle (GGUF-style)", "model.tlmb", "YES", "no",
                 "any machine, no framework needed", ms_both, float("nan")))

    # 4. interchange graph (ONNX-style) ------------------------------------
    gpath = os.path.join(ART, "model.graph.json")
    wpath = os.path.join(ART, "model.graph.weights")
    f04_onnx_style.export(gpath, wpath, params, config, vocab)
    (sess, ms_load) = timed(lambda: f04_onnx_style.InferenceSession(gpath, wpath))
    (s4, ms_gen) = timed(lambda: sess.generate(PROMPT, GEN))
    rows.append((f"interchange graph (ONNX-style, {sess.provider.name})",
                 "model.graph.json + weights", "no", "no",
                 "runtime picks the device at load", ms_load, ms_gen))

    # 5. unified memory (MLX-style) ----------------------------------------
    ppath = os.path.join(ART, "model.pool")
    hpath = os.path.join(ART, "model.pool.json")
    f05_unified_memory.export(ppath, hpath, params, config, vocab)
    (um, ms_load) = timed(lambda: f05_unified_memory.UnifiedMemoryModel(ppath, hpath))
    (s5, ms_gen) = timed(lambda: um.generate(PROMPT, GEN))
    rows.append(("unified memory (MLX-style)", "model.pool + header", "no", "no",
                 "one shared-memory machine class", ms_load, ms_gen))

    # 6. compiled engine (TensorRT-style) ----------------------------------
    edir = os.path.join(ART, "engine")
    kernel = f06_engine.build_engine(edir, params, config, vocab)
    (eng, ms_load) = timed(lambda: f06_engine.Engine(edir))
    (s6, ms_gen) = timed(lambda: eng.generate(PROMPT, GEN))
    rows.append((f"compiled engine (TensorRT-style, kernel={kernel})",
                 "engine/", "no", "no",
                 "ONLY the hardware it was built on", ms_load, ms_gen))

    # ---------------------------------------------------------------- report
    print()
    print("every format, same weights, same prompt:")
    for name, sample in [("pickle", s1), ("safetensors", s2), ("bundle", s3),
                         ("graph", s4), ("unified", s5), ("engine", s6)]:
        print(f"  {name:<12} -> {sample[:64]!r}")
    print(f"\nsafetensors loaded zero-copy off the memory map: {zero_copy}")
    print(f"unified-memory views share one mapping, no copies: {um.zero_copy_proof()}")

    print("\nthe engine is welded to its build hardware:")
    try:
        f06_engine.Engine(edir, simulate_hardware={"system": "Linux",
                                                   "machine": "sm90-gpu",
                                                   "precision": "float32"})
    except f06_engine.EngineMismatchError as exc:
        print(f"  [expected] {exc}")

    print("\nPORTABILITY CHART — most portable at the top, most specialized at the bottom")
    header = (f"  {'format':<44}{'artifact':<28}{'1 file':<8}"
              f"{'model code':<12}{'load ms':>9}{'gen ms':>9}  hardware reach")
    print(header)
    print("  " + "-" * (len(header) + 6))
    for name, art, one, code, reach, ms_l, ms_g in rows:
        gen_s = "  (incl.)" if ms_g != ms_g else f"{ms_g:9.1f}"
        print(f"  {name:<44}{art:<28}{one:<8}{code:<12}{ms_l:9.1f}{gen_s}  {reach}")
    print("\nrule of thumb: stop as high on the chart as your latency budget allows —")
    print("every row down trades hardware reach for speed.")
    print("\n(see formats/pickle_payload_demo.py for why raw pickles are unsafe:")
    print(" python -m formats.pickle_payload_demo)")


if __name__ == "__main__":
    main()
