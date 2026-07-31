# llm-deployment-formats

**The faster a model runs, the fewer machines can run it.** A model file gets
faster by locking hardware-specific choices into the file — and those choices
only fit the hardware they were made for. That is why production teams build
the same model more than once: one artifact per chip or runtime it has to
serve.

This lab makes that trade-off concrete. It trains one tiny character-level
language model (pure NumPy, seconds on CPU), then ships the *same weights*
through six deployment formats — mini-implementations of the real mechanics —
and runs the model back out of every one of them, proving bit-identical
generations, then prints the portability chart:

| # | Format | Real-world counterpart | The one idea it demonstrates |
| - | --- | --- | --- |
| 1 | pickle checkpoint | `.pt` / `torch.load` | Raw weights, maximally portable, zero speed win — and a pickle is *instructions*, so loading can execute a payload ([demo](formats/pickle_payload_demo.py)). |
| 2 | safetensors | [safetensors](https://github.com/huggingface/safetensors) (implemented from the published spec) | Plain numbers laid out the way memory needs them: nothing rebuilds, nothing executes, zero-copy load off a memory map. |
| 3 | single-file bundle | GGUF / [llama.cpp](https://github.com/ggerganov/llama.cpp) | Weights + tokenizer + chat template in one file; a bare machine with no framework and no model source can still run it (`bundle_chat.py`). |
| 4 | interchange graph | [ONNX](https://onnx.ai) + [onnxruntime](https://onnxruntime.ai) | Operations and their order are frozen at export; the *hardware* stays open — an execution-provider priority list picks the device (and fuses matmul+add) at load. |
| 5 | unified memory | [MLX](https://github.com/ml-explore/mlx) | One memory pool shared by every processor: "cpu" and "gpu" views are slices of a single mapping, `np.shares_memory` proves no copies. |
| 6 | compiled engine | [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | Everything settles at build time — shapes baked, kernels autotuned by measurement, a hardware fingerprint stamped in — so the engine *refuses to load* anywhere else. |

Rule of thumb the chart teaches: **stop as high on the chart as your latency
budget allows** — every row down trades hardware reach for speed.

## Quick start

```bash
pip install -r requirements.txt   # numpy only
python run_all.py                 # train once, export 6x, run 6x, print the chart
python -m formats.pickle_payload_demo          # why untrusted pickles are dangerous (benign demo)
python bundle_chat.py artifacts/model.tlmb "one file "   # run from the bundle alone
```

## Architecture

```mermaid
flowchart LR
    C[corpus.txt] --> T[train.py<br/>TinyLM, pure NumPy]
    T --> W[canonical weights<br/>+ config + vocab + chat template]
    W --> F1[f01 pickle<br/>model.pkl]
    W --> F2[f02 safetensors<br/>model.safetensors]
    W --> F3[f03 bundle<br/>model.tlmb]
    W --> F4[f04 graph<br/>graph.json + weights]
    W --> F5[f05 memory pool<br/>model.pool]
    W --> F6[f06 engine<br/>engine/ + fingerprint]
    F1 --> R[run_all.py harness<br/>load + generate + time each]
    F2 --> R
    F3 --> R
    F4 --> R
    F5 --> R
    F6 --> R
    R --> CH[portability chart<br/>+ identical-output proof]
```

## Code map

| Path | Responsibility |
| --- | --- |
| `corpus.txt` | Tiny original training text (about model shipping, fittingly). |
| `model/tokenizer.py` | Character tokenizer + the chat-template constant bundles carry as metadata. |
| `model/tinylm.py` | The model: embedding -> tanh MLP -> softmax, with manual-backprop training and sampling. |
| `train.py` | Trains on the corpus and returns `(model, tokenizer)`. |
| `formats/f01_pickle.py` | Checkpoint save/load via pickle. |
| `formats/pickle_payload_demo.py` | Benign `__reduce__` payload that fires during `pickle.load`, contrasted with a safetensors load that cannot. |
| `formats/f02_safetensors.py` | The safetensors layout from spec: u64 header length, JSON header with `data_offsets`, contiguous buffer; zero-copy reader. |
| `formats/f03_gguf_style.py` | Single-file bundle (magic/version/metadata/aligned tensors) + self-contained `generate()` that needs no model source. |
| `formats/f04_onnx_style.py` | Explicit operator graph + `InferenceSession` with execution-provider selection and matmul+add fusion at session build. |
| `formats/f05_unified_memory.py` | One pool file, memory-mapped once; cpu/gpu views share the mapping (asserted). |
| `formats/f06_engine.py` | Build-time kernel autotuning, per-position weight pre-reshape, hardware fingerprint, `EngineMismatchError` on foreign hardware. |
| `run_all.py` | Orchestrates train -> export x6 -> load x6 -> generate x6, checks identical outputs, prints the chart. |
| `bundle_chat.py` | "Bare machine" runner: imports only the bundle reader. |
| `real_world/README.md` | The same six steps with production tooling (torch, safetensors, llama.cpp, optimum/onnxruntime, mlx-lm, trtllm-build). |

## What is real and what is simulated

The pickle and safetensors artifacts follow the genuine formats (safetensors
byte layout is implemented from the published spec). The bundle, graph,
unified-memory, and engine modules are faithful *miniatures*: they reproduce
the defining mechanism of GGUF / ONNX / MLX / TensorRT (self-containment,
frozen graphs with pluggable providers, shared-memory views, build-time
specialization + hardware lock-in) without the production dependencies, so the
whole lab runs in seconds on any CPU. `real_world/README.md` maps each module
to the production command you would actually run.
