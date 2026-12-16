# Model deployment formats

Explore how runtime and hardware choices affect model portability. Some formats store weights for several runtimes, while compiled engines can target a specific GPU family.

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

![Model deployment formats workflow from corpus.txt to portability chart](docs/architecture.svg)

## Code map

| Path | Responsibility |
| --- | --- |
| [`corpus.txt`](corpus.txt) | Tiny original training text (about model shipping, fittingly). |
| [`model/tokenizer.py`](model/tokenizer.py) | Character tokenizer + the chat-template constant bundles carry as metadata. |
| [`model/tinylm.py`](model/tinylm.py) | The model: embedding -> tanh MLP -> softmax, with manual-backprop training and sampling. |
| [`train.py`](train.py) | Trains on the corpus and returns `(model, tokenizer)`. |
| [`formats/f01_pickle.py`](formats/f01_pickle.py) | Checkpoint save/load via pickle. |
| [`formats/pickle_payload_demo.py`](formats/pickle_payload_demo.py) | Benign `__reduce__` payload that fires during `pickle.load`, contrasted with a safetensors load that cannot. |
| [`formats/f02_safetensors.py`](formats/f02_safetensors.py) | The safetensors layout from spec: u64 header length, JSON header with `data_offsets`, contiguous buffer; zero-copy reader. |
| [`formats/f03_gguf_style.py`](formats/f03_gguf_style.py) | Single-file bundle (magic/version/metadata/aligned tensors) + self-contained `generate()` that needs no model source. |
| [`formats/f04_onnx_style.py`](formats/f04_onnx_style.py) | Explicit operator graph + `InferenceSession` with execution-provider selection and matmul+add fusion at session build. |
| [`formats/f05_unified_memory.py`](formats/f05_unified_memory.py) | One pool file, memory-mapped once; cpu/gpu views share the mapping (asserted). |
| [`formats/f06_engine.py`](formats/f06_engine.py) | Build-time kernel autotuning, per-position weight pre-reshape, hardware fingerprint, `EngineMismatchError` on foreign hardware. |
| [`run_all.py`](run_all.py) | Orchestrates train -> export x6 -> load x6 -> generate x6, checks identical outputs, prints the chart. |
| [`bundle_chat.py`](bundle_chat.py) | "Bare machine" runner: imports only the bundle reader. |
| [`real_world/README.md`](real_world/README.md) | The same six steps with production tooling (torch, safetensors, llama.cpp, optimum/onnxruntime, mlx-lm, trtllm-build). |

## What is real and what is simulated

The pickle and safetensors artifacts follow the genuine formats (safetensors
byte layout is implemented from the published spec). The bundle, graph,
unified-memory, and engine modules are faithful *miniatures*: they reproduce
the defining mechanism of GGUF / ONNX / MLX / TensorRT (self-containment,
frozen graphs with pluggable providers, shared-memory views, build-time
specialization + hardware lock-in) without the production dependencies, so the
whole lab runs in seconds on any CPU. `real_world/README.md` maps each module
to the production command you would actually run.
