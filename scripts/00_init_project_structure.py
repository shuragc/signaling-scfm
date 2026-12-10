#!/usr/bin/env python3
"""
Phase 0 Project Directory Bootstrapper (Idempotent, Windows & WSL2 compatible).

Creates the standardized directory hierarchy for the Scheme B scFM signaling project
without overwriting or deleting any existing files or downloaded datasets.
"""
from __future__ import annotations

import argparse
from pathlib import Path

STANDARD_DIRS = [
    # Configuration & Registry
    "configs",
    "configs/models",
    "configs/pathways",
    # Data Lake (strict separation of immutable raw, non-seq priors, interim, processed h5ad, metadata)
    "data/manifest",
    "data/metadata/templates",
    "data/metadata/curated",
    "data/metadata/splits",
    "data/raw/cll",
    "data/raw/mpn",
    "data/raw/external_transfer",
    "data/non_sequencing/clinical_supplements",
    "data/non_sequencing/platform_annotations",
    "data/non_sequencing/priors_regulons_motifs",
    "data/non_sequencing/proteomics_pride_cll",
    "data/non_sequencing/rppa_depmap",
    "data/interim/atac_motifs",
    "data/interim/metacells",
    "data/processed/cll",
    "data/processed/mpn",
    "data/processed/external_transfer",
    "data/processed/multimodal",
    # Documentation
    "docs",
    # Pretrained Models & LoRA Adapters (excluded from Git via .gitignore)
    "models/pretrained/scgpt_whole_human",
    "models/pretrained/geneformer_v2",
    "models/lora_adapters/cll_bcr",
    "models/lora_adapters/mpn_jakstat",
    "models/cross_modal_clip",
    # Reusable Source Package (Phase 0 -> Phase 5)
    "src/signaling_scfm/io",
    "src/signaling_scfm/qc",
    "src/signaling_scfm/metadata",
    "src/signaling_scfm/splits",
    "src/signaling_scfm/baselines",
    "src/signaling_scfm/models",
    "src/signaling_scfm/alignment",
    "src/signaling_scfm/perturbation",
    "src/signaling_scfm/eval",
    # Executable Pipeline Scripts
    "scripts",
    # Exploratory Notebooks
    "notebooks",
    # Structured Results per Phase
    "results/phase0_qc/figures",
    "results/phase0_qc/tables",
    "results/phase1_cll_pilot/figures",
    "results/phase1_cll_pilot/tables",
    "results/phase1_benchmark/figures",
    "results/phase1_benchmark/tables",
    "results/phase2_lora/figures",
    "results/phase2_lora/tables",
    "results/phase3_alignment/figures",
    "results/phase3_alignment/tables",
    "results/phase4_validation/figures",
    "results/phase4_validation/tables",
    # Automated Tests (Metadata Schema + Anti-Leakage Guards)
    "tests",
    # Runtime Logs
    "logs",
]

PYTHON_PACKAGES = [
    "src/signaling_scfm",
    "src/signaling_scfm/io",
    "src/signaling_scfm/qc",
    "src/signaling_scfm/metadata",
    "src/signaling_scfm/splits",
    "src/signaling_scfm/baselines",
    "src/signaling_scfm/models",
    "src/signaling_scfm/alignment",
    "src/signaling_scfm/perturbation",
    "src/signaling_scfm/eval",
]

GITKEEP_DIRS = [
    "data/raw",
    "data/non_sequencing",
    "data/interim",
    "data/processed",
    "models",
    "logs",
]


def init_structure(project_root: Path, dry_run: bool = False) -> None:
    created = 0
    existing = 0

    for rel in STANDARD_DIRS:
        target = project_root / rel
        if target.exists():
            existing += 1
        else:
            created += 1
            if not dry_run:
                target.mkdir(parents=True, exist_ok=True)
            print(f"[CREATE] {rel}")

    for pkg in PYTHON_PACKAGES:
        init_file = project_root / pkg / "__init__.py"
        if not init_file.exists():
            if not dry_run:
                init_file.parent.mkdir(parents=True, exist_ok=True)
                init_file.write_text('"""Signaling-from-Biology-to-Transcriptomics package."""\n', encoding="utf-8")
            print(f"[INIT]   {pkg}/__init__.py")

    for gk in GITKEEP_DIRS:
        gk_file = project_root / gk / ".gitkeep"
        if not gk_file.exists():
            if not dry_run:
                gk_file.parent.mkdir(parents=True, exist_ok=True)
                gk_file.touch()

    mode = "DRY-RUN" if dry_run else "APPLIED"
    print(f"\n[{mode}] Project root: {project_root}")
    print(f"Summary: {created} directories created, {existing} already existed (total spec: {len(STANDARD_DIRS)}).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialize Phase 0 standardized project directory structure.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Project root directory (default: parent of scripts/).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without creating directories.")
    args = parser.parse_args()
    init_structure(args.root.resolve(), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
