"""
Lightweight fine-tuning script using MLX + LoRA, exportable to Ollama.
Optimized for Apple Silicon (M1/M2/M3/M4) and minimal compute.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List

from dataset_small import data as sample_data

# ---------- CONFIG ----------
MODEL_NAME = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"  # 1.5B, 4-bit quantized
ADAPTER_DIR = "adapters"
FUSED_DIR = "fused_model"
OLLAMA_MODEL_NAME = "zenon51/ines-1.2"  # 1.5B variant
DATA_FILE = "train.jsonl"

# LoRA settings (keep small for speed/memory)
LORA_RANK = 4  # Lower = lighter (try 4, 8, 16)
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "v_proj"]  # Only attention layers

# Training settings
BATCH_SIZE = 1
LEARNING_RATE = 2e-4
ITERS = 100  # Light training run
MAX_SEQ_LEN = 512


# ---------- STEP 1: Prepare Lightweight Dataset ----------
def create_sample_dataset(path: str, data: List[Dict] = sample_data):
    """Create a tiny sample dataset (instruction format)."""
    with open(path, "w") as f:
        for d in data:
            f.write(json.dumps(d) + "\n")
    print(f"✅ Dataset created at {path} with {len(data)} samples")


# ---------- STEP 2: Run LoRA Fine-Tuning with MLX ----------
def finetune():
    """Run LoRA training using mlx-lm."""
    if not os.path.exists(DATA_FILE):
        create_sample_dataset(DATA_FILE)

    # Create the LoRA config YAML file expected by modern mlx-lm
    lora_config = f"""
lora_parameters:
  rank: {LORA_RANK}
  scale: {LORA_ALPHA / LORA_RANK}
  dropout: {LORA_DROPOUT}
"""
    with open("lora_config.yaml", "w") as f:
        f.write(lora_config)

    cmd = [
        "mlx_lm.lora",  # Use the installed entry point
        "--model",
        MODEL_NAME,
        "--train",
        "--data",
        "./data",
        "--adapter-path",
        ADAPTER_DIR,
        "--batch-size",
        str(BATCH_SIZE),
        "--learning-rate",
        str(LEARNING_RATE),
        "--iters",
        str(ITERS),
        "--max-seq-length",
        str(MAX_SEQ_LEN),
        "-c",
        "lora_config.yaml",  # Pass the YAML config here
    ]
    print("🚀 Starting MLX LoRA training...")
    subprocess.run(cmd, check=True)
    print(f"✅ Adapters saved to {ADAPTER_DIR}")


# ---------- STEP 3: Prepare Data Folder for MLX ----------
def prepare_mlx_data():
    """MLX expects train/valid/valid.jsonl + train.jsonl inside a data folder."""
    data_dir = Path("./data")
    data_dir.mkdir(exist_ok=True)
    shutil.copy(DATA_FILE, data_dir / "train.jsonl")
    # Use same data for validation (lightweight)
    shutil.copy(DATA_FILE, data_dir / "valid.jsonl")
    print("✅ MLX data folder prepared")


# ---------- STEP 4: Fuse LoRA Weights into Base Model (dequantized for export) ----------
def fuse_lora():
    """Merge adapter weights into the base model and dequantize for GGUF export."""
    cmd = [
        "python",
        "-m",
        "mlx_lm.fuse",
        "--model",
        MODEL_NAME,
        "--adapter-path",
        ADAPTER_DIR,
        "--save-path",
        FUSED_DIR,
        "--dequantize",  # llama.cpp converter needs normal float weights
    ]
    print("🔧 Fusing LoRA weights and dequantizing for export...")
    subprocess.run(cmd, check=True)
    print(f"✅ Dequantized fused model saved to {FUSED_DIR}")


# ---------- STEP 5: Convert fused HF model to GGUF ----------
LLAMA_CPP_DIR = "llama.cpp"
CONDA_ENV = "mlx-finetune"
F16_GGUF = Path("model-f16.gguf")
Q4_GGUF = Path("model.gguf")


def convert_to_gguf():
    """Convert fused HuggingFace model to a q4_0 GGUF for Ollama."""
    # 1) HF -> F16 GGUF using llama.cpp's converter inside the conda env
    convert_cmd = [
        "conda",
        "run",
        "-n",
        CONDA_ENV,
        "python",
        f"{LLAMA_CPP_DIR}/convert_hf_to_gguf.py",
        str(FUSED_DIR),
        "--outfile",
        str(F16_GGUF),
        "--outtype",
        "f16",
    ]
    print("📦 Converting fused model to F16 GGUF...")
    subprocess.run(convert_cmd, check=True)
    print(f"✅ F16 GGUF saved to {F16_GGUF}")

    # 2) Quantize F16 -> Q4_0 with llama-quantize
    quantize_cmd = [
        "llama-quantize",
        str(F16_GGUF),
        str(Q4_GGUF),
        "q4_0",
    ]
    print("📦 Quantizing F16 GGUF to Q4_0...")
    subprocess.run(quantize_cmd, check=True)
    print(f"✅ Quantized GGUF saved to {Q4_GGUF}")

    # 3) Clean up the large intermediate F16 file
    F16_GGUF.unlink(missing_ok=True)
    print("🧹 Cleaned up intermediate F16 GGUF")

    return Q4_GGUF


# ---------- STEP 6: Create Ollama Modelfile ----------
def create_ollama_modelfile(gguf_path: str):
    """Generate a Modelfile for Ollama."""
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
    """Register the model with Ollama and test it."""
    print(f"🦙 Importing into Ollama as '{OLLAMA_MODEL_NAME}'...")
    subprocess.run(
        ["ollama", "create", OLLAMA_MODEL_NAME, "-f", "Modelfile"], check=True
    )
    print(f"✅ Model created! Test with:")
    print(f'   ollama run {OLLAMA_MODEL_NAME} "Your prompt here"')


# ---------- MAIN ----------
if __name__ == "__main__":
    prepare_mlx_data()
    finetune()
    fuse_lora()
    gguf = convert_to_gguf()
    create_ollama_modelfile(str(gguf))
    import_to_ollama()
