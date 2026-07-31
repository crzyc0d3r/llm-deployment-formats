# The same six steps with production tooling

This lab's mini-implementations map one-to-one onto real workflows. With a
real checkpoint (say a small Hugging Face causal LM) the production commands
are:

| Lab module | Production equivalent |
| --- | --- |
| `f01_pickle` | `torch.save(model.state_dict(), "model.pt")` / `torch.load(...)` — never load untrusted files; prefer `weights_only=True`. |
| `f02_safetensors` | `safetensors.torch.save_file(state_dict, "model.safetensors")`; Transformers saves this by default. Spec: github.com/huggingface/safetensors |
| `f03_gguf_style` | `python convert_hf_to_gguf.py <model-dir>` from github.com/ggerganov/llama.cpp, then `llama-cli -m model.gguf` or `ollama run` — one file, no Python required. |
| `f04_onnx_style` | `optimum-cli export onnx --model <id> out/` (or `torch.onnx.export`), then `onnxruntime.InferenceSession(path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])` — the provider list is literally the priority order this lab imitates. |
| `f05_unified_memory` | `mlx_lm.convert --hf-path <id>` then `mlx_lm.generate` — Apple silicon only; the unified-memory advantage does not exist elsewhere. |
| `f06_engine` | `trtllm-build --checkpoint_dir ... --output_dir engine/` from github.com/NVIDIA/TensorRT-LLM, then run on the same GPU architecture it was built for — engines do not transfer across architectures. |

Hardware gating in practice: rows 1–4 run on any CPU box; row 5 needs Apple
silicon; row 6 needs the specific NVIDIA GPU family you built on.
