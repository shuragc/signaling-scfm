# Pretrained & Fine-tuned Model Weights Directory

> **Cloud-Sync / WSL2 Storage Note**
> Pretrained single-cell foundation model checkpoints (`scGPT`, `Geneformer V2`, multi-GB) are excluded from Git via `.gitignore`.
> For optimal training speed on **WSL2 + RTX 5090**, download checkpoints to native WSL2 ext4 storage (`~/scfm_cache/signaling_scfm/models`) using `scripts/05_download_scfm_weights.sh` rather than syncing multi-GB binaries through cloud-synced folders.

Expected layout under `${MODEL_CACHE_ROOT}` (or `models/`):
- `pretrained/geneformer_v2/Geneformer-V2-104M/`
- `pretrained/geneformer_v2/Geneformer-V2-104M_CLcancer/`
- `pretrained/geneformer_v2/Geneformer-V2-316M/`
- `pretrained/scgpt_whole_human/` (`best_model.pt`, `args.json`, `vocab.json`)
- `lora_adapters/cll_bcr/`
- `lora_adapters/mpn_jakstat/`
- `cross_modal_clip/`
