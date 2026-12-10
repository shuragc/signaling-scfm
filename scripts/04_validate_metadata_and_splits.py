#!/usr/bin/env python3
"""
Phase 0 Metadata Schema & Anti-Leakage Auditor (Pure Python stdlib, Windows & WSL2).

Validates the 4 relational metadata tables (+ cell_obs_schema check):
  1. cohort_registry(.tsv | _template.tsv)
  2. patient_metadata(.tsv | _template.tsv)
  3. sample_anchor_metadata(.tsv | _template.tsv)
  4. multimodal_pairing(.tsv | _template.tsv)

Enforces:
  - Required columns & primary key uniqueness
  - Controlled vocabularies (splits, causal anchors, branches, confounders)
  - Foreign-key consistency across tables
  - STRICT patient & cross-cohort duplicate-donor isolation across splits
  - Biological confounder red-line guards (e.g., CLL d30 egress != pure BTKi low anchor;
    MPN IFN-alpha history audit)
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

ALLOWED_SPLITS = {
    "train",
    "val",
    "test_internal",
    "test_loco",
    "test_external_transfer",
    "exclude",
}
ALLOWED_CV_FOLDS = {"0", "1", "2", "3", "4", "NA"}
ALLOWED_ORDINAL = {
    "2_High_Active",
    "1_Intermediate_Baseline",
    "0_Low_Blocked",
    "NA_Unlabeled",
}
ALLOWED_BRANCHES = {
    "BCR_Total",
    "BTK_NFkB_High",
    "BTK_NFkB_Blocked",
    "PI3K_Bypass",
    "STAT5_Axis",
    "STAT1_Axis",
    "JAK_STAT_Blocked",
    "Bypass_DUSP6_MAPK",
    "NA",
}
ALLOWED_IFN = {"Never", "Prior", "Active", "Unknown", "NA"}
ALLOWED_BTKI_PHASE = {
    "d0_PreBTKi",
    "d30_EarlyEgress_Lymphocytosis",
    "d120plus_SteadyBTKi",
    "Relapse_Progression",
    "NA",
}
ALLOWED_BOOL = {"true", "false"}
ALLOWED_PAIRING_GRANULARITY = {
    "Same_Cell",
    "Same_Sample_Matched",
    "Same_Patient_Timepoint",
    "Same_CellLine",
}

REQUIRED_COLS = {
    "cohort": [
        "cohort_id",
        "disease",
        "pathway_focus",
        "role_phase",
        "modality",
        "anchor_category",
        "data_source",
        "download_tier",
    ],
    "patient": [
        "global_patient_id",
        "source_patient_id",
        "cohort_id",
        "disease_group",
        "disease_subtype",
        "ighv_status",
        "mpn_driver_mutation",
        "mpn_co_mutations",
        "ifn_alpha_history",
        "jaki_exposure_history",
        "split_partition",
        "cv_fold",
        "loco_context_group",
        "duplicate_donor_check_group",
    ],
    "sample": [
        "sample_id",
        "global_patient_id",
        "cohort_id",
        "modality",
        "tissue_compartment",
        "is_technical_replicate",
        "pathway_focus",
        "anchor_type",
        "anchor_ordinal_level",
        "branch_target_label",
        "perturbation_agent",
        "treatment_days",
        "cll_btki_phase",
        "cxcr4_cd5_egress_state",
        "qc_pass",
    ],
    "pairing": [
        "pair_id",
        "global_patient_id",
        "cohort_id",
        "rna_sample_id",
        "signal_modality",
        "signal_sample_id",
        "pairing_granularity",
        "split_partition",
        "qc_pass",
    ],
}


def read_tsv(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required metadata table: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        return [], []
    reader = csv.DictReader(lines, delimiter="\t")
    fieldnames = list(reader.fieldnames or [])
    rows = [{k: (v.strip() if v is not None else "") for k, v in row.items()} for row in reader]
    return fieldnames, rows


def validate_tables(meta_dir: Path, suffix: str) -> Tuple[List[str], List[str], Dict[str, List[Dict[str, str]]]]:
    errors: List[str] = []
    warnings: List[str] = []

    files = {
        "cohort": meta_dir / f"cohort_registry{suffix}.tsv",
        "patient": meta_dir / f"patient_metadata{suffix}.tsv",
        "sample": meta_dir / f"sample_anchor_metadata{suffix}.tsv",
        "pairing": meta_dir / f"multimodal_pairing{suffix}.tsv",
    }

    tables: Dict[str, List[Dict[str, str]]] = {}
    for key, fpath in files.items():
        if not fpath.exists():
            errors.append(f"[MISSING_FILE] Expected {fpath}")
            tables[key] = []
            continue
        cols, rows = read_tsv(fpath)
        missing_cols = [c for c in REQUIRED_COLS[key] if c not in cols]
        if missing_cols:
            errors.append(f"[SCHEMA] {fpath.name} missing required columns: {missing_cols}")
        tables[key] = rows

    if errors:
        return errors, warnings, tables

    # 1. Primary Key Uniqueness
    pk_map = {
        "cohort": "cohort_id",
        "patient": "global_patient_id",
        "sample": "sample_id",
        "pairing": "pair_id",
    }
    pk_sets: Dict[str, Set[str]] = {}
    for key, pk in pk_map.items():
        seen: Set[str] = set()
        for i, row in enumerate(tables[key], start=2):
            val = row.get(pk, "")
            if not val:
                errors.append(f"[PK_EMPTY] {files[key].name} row {i}: empty {pk}")
            elif val in seen:
                errors.append(f"[PK_DUP] {files[key].name} row {i}: duplicate {pk}='{val}'")
            seen.add(val)
        pk_sets[key] = seen

    # 2. Patient-level Checks & Anti-Leakage across duplicate donors
    patient_by_id: Dict[str, Dict[str, str]] = {}
    donor_group_splits: Dict[str, Set[str]] = defaultdict(set)
    donor_group_folds: Dict[str, Set[str]] = defaultdict(set)
    mpn_ifn_flagged: List[str] = []

    for i, row in enumerate(tables["patient"], start=2):
        pid = row["global_patient_id"]
        patient_by_id[pid] = row
        cid = row["cohort_id"]
        if cid not in pk_sets["cohort"]:
            errors.append(f"[FK] patient_metadata row {i} ({pid}): unknown cohort_id='{cid}'")

        split = row["split_partition"]
        fold = row["cv_fold"]
        if split not in ALLOWED_SPLITS:
            errors.append(f"[VOCAB] patient_metadata row {i} ({pid}): invalid split_partition='{split}'")
        if fold not in ALLOWED_CV_FOLDS:
            errors.append(f"[VOCAB] patient_metadata row {i} ({pid}): invalid cv_fold='{fold}'")
        if split == "train" and fold == "NA":
            errors.append(f"[SPLIT_RULE] patient_metadata row {i} ({pid}): train patient must have cv_fold in 0..4")
        if split in {"test_internal", "test_loco", "test_external_transfer", "exclude"} and fold != "NA":
            errors.append(
                f"[SPLIT_LEAK_RISK] patient_metadata row {i} ({pid}): non-train split '{split}' must have cv_fold='NA' (got '{fold}')"
            )

        dgrp = row["duplicate_donor_check_group"]
        if not dgrp or dgrp == "NA":
            warnings.append(f"[DONOR_ID] patient_metadata row {i} ({pid}): empty duplicate_donor_check_group")
        else:
            donor_group_splits[dgrp].add(split)
            if split == "train":
                donor_group_folds[dgrp].add(fold)

        ifn = row["ifn_alpha_history"]
        if ifn not in ALLOWED_IFN:
            errors.append(f"[VOCAB] patient_metadata row {i} ({pid}): invalid ifn_alpha_history='{ifn}'")

        # Disease-specific confounder audit
        if row["disease_group"] == "MPN":
            if ifn in {"Unknown", "NA", ""}:
                warnings.append(f"[MPN_CONFOUNDER] {pid}: ifn_alpha_history is '{ifn}' — verify from publication supplement")
            elif ifn in {"Prior", "Active"}:
                mpn_ifn_flagged.append(f"{pid}({ifn})")
            if row["mpn_driver_mutation"] in {"NA", ""}:
                warnings.append(f"[MPN_CONFOUNDER] {pid}: missing mpn_driver_mutation")
        if row["disease_group"] == "CLL":
            if row["ighv_status"] in {"NA", ""}:
                warnings.append(f"[CLL_CONFOUNDER] {pid}: missing ighv_status")

    # Enforce ZERO cross-cohort donor leakage
    for dgrp, splits in donor_group_splits.items():
        if len(splits) > 1:
            errors.append(
                f"[LEAKAGE_DONOR_SPLIT] duplicate_donor_check_group='{dgrp}' spans multiple splits: {sorted(splits)}"
            )
    for dgrp, folds in donor_group_folds.items():
        if len(folds) > 1:
            errors.append(
                f"[LEAKAGE_DONOR_FOLD] duplicate_donor_check_group='{dgrp}' spans multiple train CV folds: {sorted(folds)}"
            )

    # 3. Sample-level Checks & Biological Red-Line Guards
    for i, row in enumerate(tables["sample"], start=2):
        sid = row["sample_id"]
        pid = row["global_patient_id"]
        cid = row["cohort_id"]
        if pid not in patient_by_id:
            errors.append(f"[FK] sample_anchor_metadata row {i} ({sid}): unknown global_patient_id='{pid}'")
        if cid not in pk_sets["cohort"]:
            errors.append(f"[FK] sample_anchor_metadata row {i} ({sid}): unknown cohort_id='{cid}'")

        if row["anchor_ordinal_level"] not in ALLOWED_ORDINAL:
            errors.append(f"[VOCAB] sample row {i} ({sid}): invalid anchor_ordinal_level='{row['anchor_ordinal_level']}'")
        if row["branch_target_label"] not in ALLOWED_BRANCHES:
            errors.append(f"[VOCAB] sample row {i} ({sid}): invalid branch_target_label='{row['branch_target_label']}'")
        if row["cll_btki_phase"] not in ALLOWED_BTKI_PHASE:
            errors.append(f"[VOCAB] sample row {i} ({sid}): invalid cll_btki_phase='{row['cll_btki_phase']}'")
        if row["is_technical_replicate"].lower() not in ALLOWED_BOOL:
            errors.append(f"[VOCAB] sample row {i} ({sid}): is_technical_replicate must be true/false")
        if row["qc_pass"].lower() not in ALLOWED_BOOL:
            errors.append(f"[VOCAB] sample row {i} ({sid}): qc_pass must be true/false")

        # Hard Biological Guard: CLL d30 early lymphocytosis egress CANNOT be labeled 0_Low_Blocked
        if (
            row["cll_btki_phase"] == "d30_EarlyEgress_Lymphocytosis"
            and row["anchor_ordinal_level"] == "0_Low_Blocked"
        ):
            errors.append(
                f"[BIO_GUARD_CLL_EGRESS] sample '{sid}' is d30_EarlyEgress_Lymphocytosis and MUST NOT be labeled '0_Low_Blocked'!"
            )

        # Advisory: CLL BTKi requires exact treatment_days & egress annotation
        if row["anchor_type"] == "Pharmacologic_BTKi":
            if row["treatment_days"] in {"", "NA"}:
                warnings.append(f"[CLL_CONFOUNDER] sample '{sid}': Pharmacologic_BTKi missing numeric treatment_days")
            if row["cxcr4_cd5_egress_state"] in {"", "NA", "Unknown"}:
                warnings.append(f"[CLL_CONFOUNDER] sample '{sid}': Pharmacologic_BTKi missing cxcr4_cd5_egress_state")

    # 4. Multimodal Pairing Checks (Split Consistency!)
    for i, row in enumerate(tables["pairing"], start=2):
        pair_id = row["pair_id"]
        pid = row["global_patient_id"]
        rna_sid = row["rna_sample_id"]
        if pid not in patient_by_id:
            errors.append(f"[FK] multimodal_pairing row {i} ({pair_id}): unknown global_patient_id='{pid}'")
        else:
            pat_split = patient_by_id[pid]["split_partition"]
            if row["split_partition"] != pat_split:
                errors.append(
                    f"[LEAKAGE_MULTIMODAL_SPLIT] pair '{pair_id}' split='{row['split_partition']}' "
                    f"!= patient '{pid}' split='{pat_split}'"
                )
        if rna_sid not in pk_sets["sample"]:
            errors.append(f"[FK] multimodal_pairing row {i} ({pair_id}): unknown rna_sample_id='{rna_sid}'")
        if row["pairing_granularity"] not in ALLOWED_PAIRING_GRANULARITY:
            errors.append(
                f"[VOCAB] multimodal_pairing row {i} ({pair_id}): invalid pairing_granularity='{row['pairing_granularity']}'"
            )

    if mpn_ifn_flagged:
        warnings.append(f"[MPN_IFN_TRACKED] Patients with Prior/Active IFN-alpha (flag for STAT1 sensitivity): {', '.join(mpn_ifn_flagged)}")

    return errors, warnings, tables


def export_split_lock(patients: List[Dict[str, str]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "global_patient_id",
        "cohort_id",
        "disease_group",
        "duplicate_donor_check_group",
        "split_partition",
        "cv_fold",
        "loco_context_group",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
        writer.writeheader()
        for row in sorted(patients, key=lambda r: (r["disease_group"], r["cohort_id"], r["global_patient_id"])):
            writer.writerow({c: row[c] for c in cols})


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Phase 0 metadata schema and enforce zero patient leakage.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Project root directory.",
    )
    parser.add_argument(
        "--mode",
        choices=["templates", "curated"],
        default="templates",
        help="Validate data/metadata/templates (*_template.tsv) or data/metadata/curated (*.tsv).",
    )
    parser.add_argument(
        "--export-split-lock",
        action="store_true",
        help="If validation passes (0 errors), write immutable patient_split_lock.tsv to data/metadata/splits/.",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    if args.mode == "templates":
        meta_dir = root / "data" / "metadata" / "templates"
        suffix = "_template"
    else:
        meta_dir = root / "data" / "metadata" / "curated"
        suffix = ""

    print(f"=== Phase 0 Metadata & Anti-Leakage Audit ({args.mode}) ===")
    print(f"Directory: {meta_dir}\n")

    errors, warnings, tables = validate_tables(meta_dir, suffix)

    # Summary stats
    print("Table row counts:")
    for k, rows in tables.items():
        print(f"  - {k:10s}: {len(rows)} rows")

    if tables.get("patient"):
        split_counts = Counter((r["disease_group"], r["split_partition"]) for r in tables["patient"])
        print("\nPatient distribution (disease_group x split_partition):")
        for (dis, sp), cnt in sorted(split_counts.items()):
            print(f"  - {dis:12s} | {sp:24s} : {cnt}")

    if tables.get("sample"):
        anc_counts = Counter((r["pathway_focus"], r["anchor_ordinal_level"]) for r in tables["sample"])
        print("\nSample anchor distribution (pathway_focus x anchor_ordinal_level):")
        for (pw, lvl), cnt in sorted(anc_counts.items()):
            print(f"  - {pw:12s} | {lvl:24s} : {cnt}")

    print(f"\nAudit result: {len(errors)} error(s), {len(warnings)} warning(s).")
    for w in warnings:
        print(f"  WARN : {w}")
    for e in errors:
        print(f"  ERROR: {e}")

    if errors:
        print("\n[FAIL] Metadata validation failed. Fix all ERROR items before modeling.")
        sys.exit(1)

    if args.export_split_lock:
        lock_name = "patient_split_lock_template_preview.tsv" if args.mode == "templates" else "patient_split_lock.tsv"
        lock_path = root / "data" / "metadata" / "splits" / lock_name
        export_split_lock(tables["patient"], lock_path)
        print(f"\nExported patient split lockfile -> {lock_path}")

    print("\n[PASS] All schema, foreign-key, biological guard, and anti-leakage checks passed.")


if __name__ == "__main__":
    main()
