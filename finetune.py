"""
Lightweight fine-tuning script using MLX + DoRA, exportable to Ollama.
Optimized for Apple Silicon (M1/M2/M3/M4) and minimal compute.

2026 SOTA pipeline for small local models:
- DoRA (weight-decomposed LoRA) instead of plain LoRA
- Prompt masking so loss focuses on completions, not prompts
- Held-out 10% validation split (real val loss, not train memorization)
- Higher LoRA rank (8) on all linear layers
- Gradient checkpointing for memory safety
- Auto-cleanup of intermediate artifacts to protect disk
"""

import json
import os
import random
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List

# ---------- CONFIG ----------
# Base model: Qwen2.5-1.5B-Instruct (4-bit). We tried LFM2.5-1.2B for
# ines-1.6 but Ollama 0.32.1's bundled llama.cpp doesn't support the dense
# LFM2 architecture yet (only the MoE variant). Reverting to Qwen gives us
# a runnable model with the same training data and 1200 iters.
MODEL_NAME = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
ADAPTER_DIR = "adapters"
FUSED_DIR = "fused_model"
OLLAMA_MODEL_NAME = "zenon51/ines-1.8"  # 1.5B + 393 examples (the original ines-1.5 dataset, no v17 examples)
DATA_FILE = "train.jsonl"

# DoRA settings (modern default; mlx-lm 0.31+)
FINE_TUNE_TYPE = "lora"      # DoRA is great but OOMs on 16 GB with rank 8 + all layers;
                                # plain LoRA at rank 8 still beats old setup (rank 4, q/v only)
LORA_RANK = 8            # Higher than 4 — base model is bigger, has more to learn
LORA_ALPHA = 16          # scale = alpha / rank = 2.0
LORA_DROPOUT = 0.05
# Targeting all linear layers (q/k/v/o + gate/up/down) instead of just q/v.
# At rank 8 and a 1.5B base this is still <0.5% trainable parameters.
NUM_LAYERS = -1          # -1 = all layers

# Training settings
BATCH_SIZE = 1
GRAD_ACCUMULATION_STEPS = 4   # Effective batch size = 1 * 4 = 4
LEARNING_RATE = 1e-4          # Lower than 2e-4 since we're masking the prompt
ITERS = 1800                  # 593 examples × ~3 iters/example; resume-friendly with save_every=100
MAX_SEQ_LEN = 768             # Safe on 16 GB unified memory with DoRA + grad-checkpoint
SEED = 42
VAL_SPLIT = 0.1               # 10% held out for real validation

# Memory safety
GRAD_CHECKPOINT = True        # Trades a bit of speed for big memory savings
CLEAR_CACHE_THRESHOLD = 8192  # Aggressively free allocator cache

# Disk safety
LLAMA_CPP_DIR = "llama.cpp"
CONDA_ENV = "mlx-finetune"
F16_GGUF = Path("model-f16.gguf")
Q4_GGUF = Path("model.gguf")


# ---------- STEP 1: Split data into train + valid ----------
def prepare_mlx_data():
    """Read train.jsonl, do a deterministic 90/10 split, write to ./data/."""
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        all_examples = [json.loads(line) for line in f if line.strip()]

    random.seed(SEED)
    indices = list(range(len(all_examples)))
    random.shuffle(indices)
    split = int(len(all_examples) * (1 - VAL_SPLIT))
    train_idx, val_idx = indices[:split], indices[split:]

    train_data = [all_examples[i] for i in train_idx]
    val_data = [all_examples[i] for i in val_idx]

    data_dir = Path("./data")
    if data_dir.exists():
        shutil.rmtree(data_dir)
    data_dir.mkdir()

    with (data_dir / "train.jsonl").open("w", encoding="utf-8") as f:
        for d in train_data:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with (data_dir / "valid.jsonl").open("w", encoding="utf-8") as f:
        for d in val_data:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"✅ Data split: {len(train_data)} train / {len(val_data)} valid (seed={SEED})")


# ---------- STEP 2: Run DoRA Fine-Tuning with MLX ----------
def finetune():
    """Run DoRA training using mlx_lm.lora."""
    lora_config = f"""
lora_parameters:
  rank: {LORA_RANK}
  scale: {LORA_ALPHA / LORA_RANK}
  dropout: {LORA_DROPOUT}
"""
    with open("lora_config.yaml", "w") as f:
        f.write(lora_config)

    cmd = [
        "mlx_lm.lora",
        "--model", MODEL_NAME,
        "--train",
        "--data", "./data",
        "--adapter-path", ADAPTER_DIR,
        "--fine-tune-type", FINE_TUNE_TYPE,
        "--num-layers", str(NUM_LAYERS),
        "--batch-size", str(BATCH_SIZE),
        "--grad-accumulation-steps", str(GRAD_ACCUMULATION_STEPS),
        "--learning-rate", str(LEARNING_RATE),
        "--iters", str(ITERS),
        "--max-seq-length", str(MAX_SEQ_LEN),
        "--mask-prompt",                  # only compute loss on completions
        "--grad-checkpoint",              # memory safety
        "--clear-cache-threshold", str(CLEAR_CACHE_THRESHOLD),
        "--seed", str(SEED),
        "-c", "lora_config.yaml",
    ]
    print("🚀 Starting MLX DoRA training...")
    subprocess.run(cmd, check=True)
    print(f"✅ Adapters saved to {ADAPTER_DIR}")


# ---------- STEP 3: Fuse LoRA + Dequantize ----------
def fuse_lora():
    """Merge adapter weights into the base model and dequantize for GGUF export."""
    cmd = [
        "python", "-m", "mlx_lm.fuse",
        "--model", MODEL_NAME,
        "--adapter-path", ADAPTER_DIR,
        "--save-path", FUSED_DIR,
        "--dequantize",  # GGUF converter needs normal float weights
    ]
    print("🔧 Fusing DoRA and dequantizing for export...")
    subprocess.run(cmd, check=True)
    print(f"✅ Dequantized fused model saved to {FUSED_DIR}")


# ---------- STEP 4: Convert to GGUF ----------
def convert_to_gguf() -> Path:
    """Convert fused HF model → F16 GGUF → Q4_0 GGUF (for Ollama)."""
    # Free up disk: drop the 1.5B cache if it's still around
    cache_15b = Path.home() / ".cache/huggingface/hub/models--mlx-community--Qwen2.5-1.5B-Instruct-4bit"
    if cache_15b.exists():
        shutil.rmtree(cache_15b, ignore_errors=True)
        print("🧹 Cleaned up old 1.5B model cache")

    convert_cmd = [
        "conda", "run", "-n", CONDA_ENV, "python",
        f"{LLAMA_CPP_DIR}/convert_hf_to_gguf.py",
        str(FUSED_DIR),
        "--outfile", str(F16_GGUF),
        "--outtype", "f16",
    ]
    print("📦 Converting fused model to F16 GGUF...")
    subprocess.run(convert_cmd, check=True)
    print(f"✅ F16 GGUF saved to {F16_GGUF}")

    quantize_cmd = ["llama-quantize", str(F16_GGUF), str(Q4_GGUF), "q4_0"]
    print("📦 Quantizing F16 GGUF to Q4_0...")
    subprocess.run(quantize_cmd, check=True)
    print(f"✅ Quantized GGUF saved to {Q4_GGUF}")

    # Clean up the large F16 intermediate to save disk
    F16_GGUF.unlink(missing_ok=True)
    print("🧹 Cleaned up intermediate F16 GGUF")

    return Q4_GGUF


# ---------- STEP 5: Create Ollama Modelfile ----------
def create_ollama_modelfile(gguf_path: Path):
    """Generate a Modelfile for Ollama using the Qwen2.5 chat template."""
    modelfile = f"""FROM {gguf_path}
PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER stop "<|im_end|>"
TEMPLATE \"\"\"<|im_start|>system
You are a helpful assistant.
<|im_end|>
<|im_start|>user
{{{{ .Prompt }}}}<|im_end|>
<|im_start|>assistant
{{{{ .Response }}}}<|im_end|>
\"\"\"
"""
    with open("Modelfile", "w") as f:
        f.write(modelfile)
    print("✅ Modelfile created")


# ---------- STEP 6: Import into Ollama ----------
def import_to_ollama():
    """Register the model with Ollama."""
    print(f"🦙 Importing into Ollama as '{OLLAMA_MODEL_NAME}'...")
    subprocess.run(
        ["ollama", "create", OLLAMA_MODEL_NAME, "-f", "Modelfile"],
        check=True,
    )
    print(f"✅ Model created! Test with:")
    print(f'   ollama run {OLLAMA_MODEL_NAME} "Your prompt here"')

    # Free up disk: drop the fused HF model — we don't need it anymore
    fused_path = Path(FUSED_DIR)
    if fused_path.exists():
        shutil.rmtree(fused_path, ignore_errors=True)
        print("🧹 Cleaned up fused_model/ to save disk")


# ---------- MAIN ----------
if __name__ == "__main__":
    prepare_mlx_data()
    finetune()
    fuse_lora()
    gguf = convert_to_gguf()
    create_ollama_modelfile(gguf)
    import_to_ollama()
