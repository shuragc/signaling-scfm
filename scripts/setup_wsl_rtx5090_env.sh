#!/usr/bin/env bash
# Phase 0 Environment Setup for WSL2 Ubuntu + RTX 5090 Laptop (Blackwell sm_120)
# Prerequisites on Windows PowerShell (Admin):
#   wsl --install -d Ubuntu-24.04
#   Copy scripts/wslconfig_template.txt to %USERPROFILE%\.wslconfig && wsl --shutdown
set -euo pipefail

echo "=== 1. Check GPU passthrough in WSL2 ==="
nvidia-smi

echo "=== 2. Install uv (fast Python package manager) if missing ==="
if ! command -v uv &>/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "=== 3. Create Python 3.11 virtual environment for scFM + multi-omics ==="
ENV_DIR="${HOME}/envs/signaling_scfm"
uv venv --python 3.11 "${ENV_DIR}"
source "${ENV_DIR}/bin/activate"

echo "=== 4. Install PyTorch with CUDA 12.8+ (Blackwell sm_120 native SDPA) ==="
uv pip install --upgrade pip
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

echo "=== 5. Install core single-cell, LoRA, pathway, and ATAC packages ==="
uv pip install \
  anndata scanpy scvi-tools \
  transformers accelerate peft datasets safetensors huggingface_hub \
  decoupler omnipath gseapy \
  snapatac2 pychromvar \
  scipy scikit-learn statsmodels lifelines pandas pyarrow openpyxl \
  matplotlib seaborn umap-learn leidenalg igraph \
  jupyterlab ipykernel

echo "=== 6. Smoke-test RTX 5090 bf16 + native SDPA ==="
python - <<'PY'
import torch, torch.nn.functional as F
print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda, "Available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA not available in WSL2!"
print("Device:", torch.cuda.get_device_name(0), "Capability:", torch.cuda.get_device_capability(0))
q = torch.randn(2, 8, 512, 64, device="cuda", dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn_like(q)
out = F.scaled_dot_product_attention(q, k, v)
print("SDPA bf16 OK:", out.shape, out.dtype)
PY
echo "=== Phase 0 WSL2 environment setup complete! ==="
