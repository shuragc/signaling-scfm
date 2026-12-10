"""Command-line interface for signaling_scfm."""
import argparse
from pathlib import Path
import anndata as ad
import pandas as pd
from .engine import SignalingInferenceEngine


def main():
    ap = argparse.ArgumentParser(description="Signaling-scFM: Deconfounded BCR/JAK-STAT & Cross-Modal CLIP Inference")
    ap.add_argument("--input", required=True, help="Input .h5ad or .tsv/.csv expression matrix (samples x genes)")
    ap.add_argument("--output", required=True, help="Output .tsv file path")
    ap.add_argument("--pathway", choices=["bcr", "jakstat", "both"], default="bcr")
    ap.add_argument("--phospho", action="store_true", help="Also output Phase 3 CLIP zero-shot inferred phospho-sites")
    ap.add_argument("--atac", action="store_true", help="Also output Phase 3 CLIP inferred CLL ATAC chromatin state")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--gf-dir", default=None, help="Path to Geneformer-V2-104M weights (or set SIGNALING_SCFM_GF_DIR)")
    ap.add_argument("--ckpt-dir", default=None, help="Path to checkpoints directory (or set SIGNALING_SCFM_CKPT_DIR)")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    inp = Path(args.input)
    if inp.suffix.lower() == ".h5ad":
        data = ad.read_h5ad(inp)
    else:
        sep = "\t" if inp.suffix.lower() in (".tsv", ".txt") else ","
        data = pd.read_csv(inp, sep=sep, index_col=0)

    eng = SignalingInferenceEngine(gf_base_dir=args.gf_dir, checkpoint_root=args.ckpt_dir, device=args.device)
    parts = []
    if args.pathway in ("bcr", "both"):
        parts.append(eng.score_bcr(data, batch_size=args.batch_size))
    if args.pathway in ("jakstat", "both"):
        parts.append(eng.score_jakstat(data, batch_size=args.batch_size))
    if args.phospho:
        parts.append(eng.predict_phospho(data, tower="heme155", batch_size=args.batch_size).add_prefix("phospho_"))
    if args.atac:
        parts.append(eng.predict_atac(data, batch_size=args.batch_size).add_prefix("atac_"))

    out_df = pd.concat(parts, axis=1)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, sep="\t")
    print(f"Saved signaling_scfm predictions ({out_df.shape}) -> {args.output}")


if __name__ == "__main__":
    main()
