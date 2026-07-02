# Ines Fine-Tune

A lightweight LoRA fine-tuning pipeline for **Qwen2.5-1.5B-Instruct** on Apple Silicon (M1/M2/M3/M4), with one-command export to **Ollama** (GGUF, q4_0). Tuned to give the model a bubbly, witty "Ines" persona.

> **What this is:** a small, end-to-end MLX pipeline that takes a HuggingFace-format instruction dataset, runs a LoRA fine-tune, fuses the adapter, exports to GGUF, and registers the result with Ollama — all in a single `python3 finetune.py` invocation.

---

## Table of contents

- [Features](#features)
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [How the pipeline works](#how-the-pipeline-works)
- [Configuration](#configuration)
- [Training dataset](#training-dataset)
- [Publishing to the Ollama registry](#publishing-to-the-ollama-registry)
- [Project layout](#project-layout)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## Features

- **Apple Silicon native** — runs through Apple's [MLX](https://github.com/ml-explore/mlx) framework; no CUDA required.
- **LoRA fine-tuning** — keeps the base model frozen, only ~2.6M trainable parameters (0.17%).
- **End-to-end automation** — one script does training → fusion → GGUF conversion → Ollama import.
- **Ollama-ready output** — quantized to `q4_0` for fast local inference.
- **Lightweight by design** — 1.5B base + small dataset = trains in a few minutes on an M-series Mac.

---

## Architecture

```
   train.jsonl
       │
       ▼
┌──────────────────┐
│  prepare_mlx_data│  → ./data/{train,valid}.jsonl
└──────────────────┘
       │
       ▼
┌──────────────────┐
│   finetune()     │  → mlx_lm.lora (Qwen2.5-1.5B-Instruct-4bit)
│   (LoRA)         │  → ./adapters/adapters.safetensors
└──────────────────┘
       │
       ▼
┌──────────────────┐
│   fuse_lora()    │  → mlx_lm.fuse --dequantize
│   (dequantize)   │  → ./fused_model/
└──────────────────┘
       │
       ▼
┌──────────────────┐
│ convert_to_gguf()│  → convert_hf_to_gguf.py (in mlx-finetune env)
│                  │  → llama-quantize q4_0
│                  │  → ./model.gguf
└──────────────────┘
       │
       ▼
┌──────────────────┐
│create_modelfile()│  → ./Modelfile
└──────────────────┘
       │
       ▼
┌──────────────────┐
│import_to_ollama()│  → ollama create zenon51/ines-1.2
└──────────────────┘
```

---

## Requirements

- **Hardware:** Apple Silicon Mac (M1 or newer) running macOS.
- **Ollama:** [Install from ollama.com](https://ollama.com/download).
- **Homebrew:** for installing `llama-quantize` and `git`.
- **Conda:** [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or Anaconda.
- **Disk:** ~5 GB free (1.5B model + fused + intermediate F16 GGUF).
- **RAM:** 8 GB minimum, 16 GB recommended.

---

## Quick start

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/ines-fine-tune.git
cd ines-fine-tune

# 2. One-time setup: create the conda env, install MLX + tools
zsh setup.zsh

# 3. Install llama-quantize (system-wide)
brew install llama.cpp

# 4. Run the full pipeline (training + Ollama import)
python3 finetune.py

# 5. Test it
ollama run zenon51/ines-1.2 "What is the capital of France?"
```

> ℹ️ The first run downloads the base model (~880 MB). Subsequent runs use the cached copy.

---

## How the pipeline works

`finetune.py` runs the following steps in order:

1. **`prepare_mlx_data()`** — copies `train.jsonl` into `./data/` as `train.jsonl` and `valid.jsonl` (MLX requires a folder with both files).
2. **`finetune()`** — invokes `mlx_lm.lora` with the YAML config in `lora_config.yaml`. Trains for 100 iters on the small dataset.
3. **`fuse_lora()`** — merges the LoRA adapter into the base model and dequantizes it back to fp16. Required because `llama.cpp`'s converter can't read MLX's 4-bit-quantized tensors.
4. **`convert_to_gguf()`** — runs `convert_hf_to_gguf.py` (inside the `mlx-finetune` conda env) to produce an F16 GGUF, then `llama-quantize` to compress to `q4_0`. Removes the F16 intermediate.
5. **`create_ollama_modelfile()`** — writes a `Modelfile` that points at `model.gguf` with the Qwen2.5 chat template.
6. **`import_to_ollama()`** — calls `ollama create zenon51/ines-1.2 -f Modelfile`.

---

## Configuration

All knobs are at the top of `finetune.py`:

| Variable | Default | Description |
|---|---|---|
| `MODEL_NAME` | `mlx-community/Qwen2.5-1.5B-Instruct-4bit` | Base HF/MLX model to fine-tune. |
| `ADAPTER_DIR` | `adapters` | Where LoRA weights are written. |
| `FUSED_DIR` | `fused_model` | Where the merged + dequantized model is written. |
| `OLLAMA_MODEL_NAME` | `zenon51/ines-1.2` | Target name in Ollama. |
| `DATA_FILE` | `train.jsonl` | Source training data. |
| `LORA_RANK` | `4` | LoRA rank (lower = lighter). |
| `LORA_ALPHA` | `16` | LoRA alpha (scale = alpha / rank). |
| `LORA_DROPOUT` | `0.05` | Dropout rate inside LoRA. |
| `BATCH_SIZE` | `1` | Training batch size. |
| `LEARNING_RATE` | `2e-4` | Optimizer LR. |
| `ITERS` | `100` | Number of training iterations. |
| `MAX_SEQ_LEN` | `512` | Max context length. |

For LoRA-specific tuning, edit `lora_config.yaml` (auto-generated by `finetune.py`).

---

## Training dataset

`train.jsonl` is a JSON Lines file with one record per line:

```json
{"prompt": "What is the capital of France?", "completion": " Oh, that's Paris! 🗼"}
```

The current `train.jsonl` ships **37 hand-curated examples** covering:

- Bubbly general Q&A
- Adaptive thinking styles (ADHD, structured, visual, intuitive)
- Interruption recovery ("where was I?")
- Cognitive twin / profile calibration
- Summarization, coding, productivity
- Witty onboarding / support

To add or replace examples, edit `train.jsonl` directly. Each line is a complete JSON object — no trailing commas or comments.

If you delete `train.jsonl`, the script will recreate it from the in-repo fallback in `dataset_small.py`.

---

## Publishing to the Ollama registry

To share your model publicly:

```bash
# Log in once
ollama login

# Push the local model
ollama push zenon51/ines-1.2
```

Make sure `OLLAMA_MODEL_NAME` in `finetune.py` includes your namespace (e.g. `yourname/ines-1.2`).

---

## Project layout

```
ines-fine-tune/
├── finetune.py              # Main pipeline script
├── setup.zsh                # One-time conda env setup
├── lora_config.yaml         # LoRA hyperparameters (auto-generated)
├── Modelfile                # Ollama Modelfile (auto-generated)
├── train.jsonl              # Training data
├── dataset_small.py         # Fallback dataset used if train.jsonl is missing
├── LICENSE                  # MIT
├── README.md                # This file
├── .gitignore
├── data/                    # Created at runtime (gitignored)
├── adapters/                # LoRA weights (gitignored)
├── fused_model/             # Merged model (gitignored)
├── model.gguf               # Final quantized model (gitignored)
└── llama.cpp/               # Sparse checkout for converter (gitignored)
```

---

## Troubleshooting

### `unknown data type: U32` from Ollama
The fused model is still in MLX 4-bit format. `fuse_lora()` must be called with `--dequantize`. (This script already does that.)

### `KeyError: 'scale'` from `mlx_lm.lora`
Your `mlx-lm` is too old. Update: `pip install -U mlx-lm`. The YAML config in this repo matches the new format.

### `No module named llama_cpp.convert`
You're trying to convert GGUF via the inference library. This pipeline uses `llama.cpp`'s `convert_hf_to_gguf.py` (a separate dependency), invoked through the `mlx-finetune` conda env. Run `zsh setup.zsh` to set it up, or see `convert_to_gguf()` in `finetune.py`.

### Ollama push fails with a network error
The Cloudflare R2 upload can drop connections. Retry: `ollama push zenon51/ines-1.2`.

### Training loss is high / model sounds incoherent
You probably need **more data**. 37 examples is enough to teach a persona but not enough to learn new knowledge. Generate more synthetic examples or pull from a public dataset that matches your target voice.

---

## License

[MIT](./LICENSE)
