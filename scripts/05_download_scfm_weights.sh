#!/usr/bin/env bash
# Phase 0 Pretrained scFM Weights Downloader (WSL2 Ubuntu Recommended)
# Downloads Geneformer V2 (Hugging Face: ctheodoris/Geneformer) and
# scGPT whole-human checkpoint (Bo Wang Lab Google Drive) into native WSL2 ext4 cache
# to avoid cloud-sync locks and maximize RTX 5090 DataLoader I/O throughput.
set -euo pipefail

MODEL_CACHE_ROOT="${MODEL_CACHE_ROOT:-${HOME}/scfm_cache/signaling_scfm/models/pretrained}"
GF_VARIANT="${GF_VARIANT:-Geneformer-V2-104M}"   # Options: Geneformer-V2-104M | Geneformer-V2-104M_CLcancer | Geneformer-V2-316M
DOWNLOAD_SCGPT="${DOWNLOAD_SCGPT:-1}"
DOWNLOAD_GENEFORMER="${DOWNLOAD_GENEFORMER:-1}"

mkdir -p "${MODEL_CACHE_ROOT}/geneformer_v2" "${MODEL_CACHE_ROOT}/scgpt_whole_human"
echo "=== Target scFM Pretrained Cache: ${MODEL_CACHE_ROOT} ==="

if [[ "${DOWNLOAD_GENEFORMER}" == "1" ]]; then
  echo ""
  echo "[1/2] Downloading Geneformer V2 (${GF_VARIANT}) from Hugging Face (ctheodoris/Geneformer)..."
  if command -v hf >/dev/null 2>&1; then
    hf download ctheodoris/Geneformer \
      --include "${GF_VARIANT}/*" "geneformer/*" \
      --local-dir "${MODEL_CACHE_ROOT}/geneformer_v2"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download ctheodoris/Geneformer \
      --include "${GF_VARIANT}/*" "geneformer/*" \
      --local-dir "${MODEL_CACHE_ROOT}/geneformer_v2"
  else
    python - <<PY
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="ctheodoris/Geneformer",
    allow_patterns=["${GF_VARIANT}/*", "geneformer/*"],
    local_dir="${MODEL_CACHE_ROOT}/geneformer_v2",
)
print("Geneformer V2 downloaded successfully.")
PY
  fi
  ls -lh "${MODEL_CACHE_ROOT}/geneformer_v2/${GF_VARIANT}" || true
fi

if [[ "${DOWNLOAD_SCGPT}" == "1" ]]; then
  echo ""
  echo "[2/2] Downloading scGPT whole-human checkpoint (bowang-lab/scGPT)..."
  if ! command -v gdown >/dev/null 2>&1; then
    echo "Installing gdown..."
    pip install -q gdown
  fi
  gdown --folder "https://drive.google.com/drive/folders/1oWh_-ZRdhtoGQ2Fw24HP41FgLoomVo-y" \
    -O "${MODEL_CACHE_ROOT}/scgpt_whole_human" --remaining-ok
  ls -lh "${MODEL_CACHE_ROOT}/scgpt_whole_human" || true
fi

echo ""
echo "=== Verification Check ==="
echo "Expected Geneformer files : ${MODEL_CACHE_ROOT}/geneformer_v2/${GF_VARIANT}/(config.json, model.safetensors)"
echo "Expected scGPT files      : ${MODEL_CACHE_ROOT}/scgpt_whole_human/(best_model.pt, args.json, vocab.json)"
echo "Tip: Set export SIGNALING_MODEL_CACHE=${MODEL_CACHE_ROOT} in your ~/.bashrc"
