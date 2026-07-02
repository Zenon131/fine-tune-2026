# =============================================================================
# Ines Fine-Tune — One-time environment setup
# =============================================================================
# Run once per machine:  zsh setup.zsh
# Creates the mlx-finetune conda env and installs every Python dependency
# required by finetune.py.
# =============================================================================

# Create conda environment (if not already created)
conda create -n mlx-finetune python=3.11 -y

# Activate the environment for the rest of this script
conda activate mlx-finetune

# Make sure pip is available inside the env
conda install -y pip

# --- MLX (Apple Silicon training) ---
python -m pip install --upgrade mlx mlx-lm

# --- HuggingFace stack (used by llama.cpp's converter) ---
python -m pip install --upgrade transformers datasets sentencepiece protobuf gguf

# --- llama-cpp-python (inference bindings, optional) ---
python -m pip install --upgrade llama-cpp-python

# =============================================================================
# System-level tools (install these separately, outside of conda)
# =============================================================================
# Ollama (macOS app):   https://ollama.com/download
# llama-quantize:       brew install llama.cpp
# Git (if not present): xcode-select --install
#
# After setup, run the pipeline with:
#   python3 finetune.py
# =============================================================================
