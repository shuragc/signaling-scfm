#!/usr/bin/env python3
"""
Phase 0 Cross-Platform Manifest-Driven Data Download & Verification Manager.
Works identically on Windows PowerShell and WSL2 Ubuntu using Python 3 stdlib + curl.

Features:
  - Single source of truth: configs/download_manifest.tsv
  - Local warehouse awareness: inspects data/manifest/local_warehouse_index.tsv
  - Selective tiered downloads: --tier pilot | cll_core | mpn_core | external_transfer | non_seq | all
  - Cohort/item filtering: --cohort GSE21029 GSE111014
  - Safe atomic downloads (*.part -> final path); only uses curl -C - if .part exists and > 0 bytes
  - Automatic fallback URL support (e.g., PRIDE HTTPS -> FTP)
  - Magic-byte & HTML-error integrity verification + SHA256 receipt export (TSV + JSON)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

TIER_ALIASES = {
    "non_seq": {"non_seq_rppa", "non_seq_proteomics", "non_seq_priors", "non_seq_gpl"},
    "datasets": {"pilot", "cll_core", "mpn_core", "external_transfer"},
    "all": {
        "pilot",
        "cll_core",
        "mpn_core",
        "external_transfer",
        "non_seq_rppa",
        "non_seq_proteomics",
        "non_seq_priors",
        "non_seq_gpl",
    },
}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_wsl() -> bool:
    return platform.system().lower() == "linux" and "microsoft" in platform.release().lower()


def normalize_warehouse_path(raw_path: str) -> List[Path]:
    """Convert semicolon-separated Windows warehouse paths to OS-appropriate Path objects."""
    out: List[Path] = []
    for part in raw_path.split(";"):
        p = part.strip()
        if not p:
            continue
        if os.name == "posix" and len(p) >= 2 and p[1] == ":":
            drive = p[0].lower()
            rest = p[2:].replace("\\", "/").lstrip("/")
            out.append(Path(f"/mnt/{drive}/{rest}"))
        else:
            out.append(Path(p))
    return out


def load_tsv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [{k: (v.strip() if v is not None else "") for k, v in r.items()} for r in csv.DictReader(f, delimiter="\t")]


def check_file_integrity(path: Path, expected_format: str) -> str:
    if not path.exists():
        return "MISSING"
    size = path.stat().st_size
    if size <= 0:
        return "FAIL_EMPTY"

    fmt = expected_format.lower()
    with path.open("rb") as f:
        head = f.read(512)

    if fmt == "gz":
        return "OK_GZIP" if head[:2] == b"\x1f\x8b" else "FAIL_BAD_GZIP_HEADER"
    if fmt == "tar":
        return "OK_TAR" if size >= 1024 else "FAIL_TINY_TAR"
    if fmt == "xlsx":
        return "OK_XLSX" if head[:2] == b"PK" else "FAIL_BAD_ZIP_HEADER"

    # Guard against 404/AccessDenied HTML pages saved as TSV/CSV/GMT
    head_txt = head.decode("utf-8", errors="ignore").lower()
    for bad_sig in ("<!doctype html", "<html", "404 not found", "accessdenied"):
        if bad_sig in head_txt:
            return "FAIL_HTML_ERROR"
    return "OK_TEXT"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def find_curl() -> Optional[str]:
    if os.name == "nt":
        return shutil.which("curl.exe") or shutil.which("curl")
    return shutil.which("curl")


def download_with_curl(curl_bin: str, url: str, part_path: Path, timeout_sec: int = 3600) -> int:
    has_partial = part_path.exists() and part_path.stat().st_size > 0
    base_cmd = [
        curl_bin,
        "-fSL",
        "--retry",
        "4",
        "--retry-delay",
        "5",
        "--connect-timeout",
        "30",
        "--max-time",
        str(timeout_sec),
    ]
    if os.name == "nt":
        base_cmd.append("--ssl-no-revoke")

    if has_partial:
        cmd = base_cmd + ["-C", "-", "-o", str(part_path), url]
        res = subprocess.run(cmd)
        if res.returncode == 0:
            return 0
        # Server may reject Range header; remove partial and retry fresh
        part_path.unlink(missing_ok=True)

    cmd_fresh = base_cmd + ["-o", str(part_path), url]
    return subprocess.run(cmd_fresh).returncode


def download_with_urllib(url: str, part_path: Path, timeout_sec: int = 120) -> int:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "signaling-scfm-phase0/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp, part_path.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 256)
        return 0
    except Exception as exc:
        print(f"  [urllib error] {exc}", file=sys.stderr)
        return 1


def download_item(
    project_root: Path,
    item: Dict[str, str],
    curl_bin: Optional[str],
    force: bool = False,
) -> Tuple[str, str]:
    dest = project_root / Path(item["dest_rel_path"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    fmt = item["expected_format"]

    if dest.exists() and not force:
        status = check_file_integrity(dest, fmt)
        if status.startswith("OK_"):
            sz_mb = dest.stat().st_size / (1024 * 1024)
            return "SKIP_VERIFIED", f"{sz_mb:.2f} MB ({status})"
        print(f"  [WARN] Existing file failed integrity ({status}); re-downloading: {item['dest_rel_path']}")

    urls = [item["primary_url"]]
    if item.get("fallback_url"):
        urls.append(item["fallback_url"])

    part_path = Path(str(dest) + ".part")
    for idx, url in enumerate(urls, start=1):
        print(f"  -> Fetching ({idx}/{len(urls)}): {url}")
        if curl_bin:
            code = download_with_curl(curl_bin, url, part_path)
        else:
            code = download_with_urllib(url, part_path)

        if code == 0 and part_path.exists() and part_path.stat().st_size > 0:
            status = check_file_integrity(part_path, fmt)
            if status.startswith("OK_"):
                part_path.replace(dest)
                sz_mb = dest.stat().st_size / (1024 * 1024)
                return "DOWNLOADED_OK", f"{sz_mb:.2f} MB ({status})"
            print(f"  [WARN] Downloaded payload failed integrity check ({status}); discarding .part")
            part_path.unlink(missing_ok=True)
        else:
            print(f"  [WARN] Attempt failed (exit={code}) for {url}")
            part_path.unlink(missing_ok=True)

    return "FAILED", "All URLs failed or corrupted"


def audit_warehouse(project_root: Path) -> None:
    wh_file = project_root / "data" / "manifest" / "local_warehouse_index.tsv"
    if not wh_file.exists():
        print("[WARN] local_warehouse_index.tsv not found.")
        return

    rows = load_tsv(wh_file)
    found = 0
    missing = 0
    print("=== Local Warehouse Reuse Audit ===")
    for r in rows:
        paths = normalize_warehouse_path(r["warehouse_path"])
        exists_all = bool(paths) and all(p.exists() for p in paths)
        tag = "AVAILABLE" if exists_all else "UNREACHABLE"
        if exists_all:
            found += 1
        else:
            missing += 1
        print(f"  [{tag:11s}] {r['dataset_id']:22s} | {r['category']:15s} | {r['action_taken']}")
    print(f"Warehouse summary: {found} available, {missing} unreachable/outside-sandbox (total {len(rows)} entries).\n")


def expand_tiers(tiers: List[str]) -> set[str]:
    selected: set[str] = set()
    for t in tiers:
        if t in TIER_ALIASES:
            selected.update(TIER_ALIASES[t])
        else:
            selected.add(t)
    return selected


def write_receipts(project_root: Path, manifest_rows: List[Dict[str, str]]) -> Tuple[int, int, int]:
    receipt_rows = []
    ok_cnt = 0
    miss_cnt = 0
    bad_cnt = 0

    for item in manifest_rows:
        dest = project_root / Path(item["dest_rel_path"])
        status = check_file_integrity(dest, item["expected_format"])
        if status.startswith("OK_"):
            ok_cnt += 1
            sz = dest.stat().st_size
            sha = sha256_file(dest)
            mtime = datetime.fromtimestamp(dest.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        elif status == "MISSING":
            miss_cnt += 1
            sz, sha, mtime = 0, "", ""
        else:
            bad_cnt += 1
            sz = dest.stat().st_size if dest.exists() else 0
            sha, mtime = "", ""

        receipt_rows.append(
            {
                "item_id": item["item_id"],
                "tier": item["tier"],
                "cohort_id": item["cohort_id"],
                "relative_path": item["dest_rel_path"],
                "size_bytes": sz,
                "size_mb": round(sz / (1024 * 1024), 3),
                "integrity": status,
                "sha256": sha,
                "last_write_utc": mtime,
                "verified_at_utc": utc_now(),
            }
        )

    out_tsv = project_root / "data" / "manifest" / "download_receipt.tsv"
    out_json = project_root / "data" / "manifest" / "download_receipt.json"
    out_tsv.parent.mkdir(parents=True, exist_ok=True)

    with out_tsv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(receipt_rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(receipt_rows)
    out_json.write_text(json.dumps(receipt_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    return ok_cnt, miss_cnt, bad_cnt


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0 manifest-driven download & verification manager.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Project root directory.",
    )
    parser.add_argument(
        "--tier",
        nargs="+",
        default=["pilot"],
        help="Tiers to fetch: pilot, cll_core, mpn_core, external_transfer, non_seq_rppa, non_seq_proteomics, non_seq_priors, non_seq_gpl, non_seq, datasets, all",
    )
    parser.add_argument(
        "--cohort",
        nargs="*",
        default=None,
        help="Optional explicit cohort_id filter (e.g., --cohort GSE21029 GSE111014).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Show download plan without fetching files.")
    parser.add_argument("--verify-only", action="store_true", help="Verify existing files and export SHA256 receipts.")
    parser.add_argument("--check-warehouse", action="store_true", help="Audit local_warehouse_index.tsv availability.")
    parser.add_argument("--force", action="store_true", help="Re-download even if verified file exists.")
    args = parser.parse_args()

    root = args.root.resolve()
    manifest_path = root / "configs" / "download_manifest.tsv"
    if not manifest_path.exists():
        print(f"[ERROR] Manifest not found: {manifest_path}", file=sys.stderr)
        sys.exit(1)

    manifest_rows = load_tsv(manifest_path)

    if args.check_warehouse:
        audit_warehouse(root)

    if args.verify_only:
        ok_cnt, miss_cnt, bad_cnt = write_receipts(root, manifest_rows)
        print(f"=== Verification Summary (Manifest total: {len(manifest_rows)} items) ===")
        print(f"  OK_VERIFIED : {ok_cnt}")
        print(f"  MISSING     : {miss_cnt}")
        print(f"  CORRUPTED   : {bad_cnt}")
        print(f"  Receipts    : {root / 'data/manifest/download_receipt.tsv'}")
        sys.exit(1 if bad_cnt > 0 else 0)

    selected_tiers = expand_tiers(args.tier)
    cohort_filter = set(args.cohort) if args.cohort else None

    targets = [
        r
        for r in manifest_rows
        if (cohort_filter is not None and r["cohort_id"] in cohort_filter)
        or (cohort_filter is None and r["tier"] in selected_tiers)
    ]

    est_total_mb = sum(float(r["approx_size_mb"] or 0.0) for r in targets)
    print(f"=== Phase 0 Download Plan ({'DRY-RUN' if args.dry_run else 'EXECUTE'}) ===")
    print(f"Project root : {root}")
    print(f"Selected     : {len(targets)} file(s), ~{est_total_mb:.1f} MB estimated")
    print(f"Filter       : {'cohorts=' + ','.join(sorted(cohort_filter)) if cohort_filter else 'tiers=' + ','.join(sorted(selected_tiers))}\n")

    if args.dry_run:
        have, need = 0, 0
        need_mb = 0.0
        for item in targets:
            dest = root / Path(item["dest_rel_path"])
            st = check_file_integrity(dest, item["expected_format"])
            if st.startswith("OK_"):
                have += 1
                tag = "HAVE"
            else:
                need += 1
                need_mb += float(item["approx_size_mb"] or 0.0)
                tag = "NEED" if st == "MISSING" else f"REDO({st})"
            print(f"  [{tag:12s}] {item['tier']:18s} | {item['cohort_id']:10s} | {float(item['approx_size_mb']):6.1f} MB | {item['dest_rel_path']}")
        print(f"\nDry-run summary: {have} ready, {need} pending (~{need_mb:.1f} MB remaining).")
        return

    curl_bin = find_curl()
    print(f"Downloader backend: {curl_bin if curl_bin else 'python urllib'}\n")

    stats = {"SKIP_VERIFIED": 0, "DOWNLOADED_OK": 0, "FAILED": 0}
    for i, item in enumerate(targets, start=1):
        print(f"[{i}/{len(targets)}] {item['item_id']} ({item['cohort_id']}) -> {item['dest_rel_path']}")
        outcome, detail = download_item(root, item, curl_bin, force=args.force)
        stats[outcome] = stats.get(outcome, 0) + 1
        print(f"  => {outcome}: {detail}")

    ok_cnt, miss_cnt, bad_cnt = write_receipts(root, manifest_rows)
    print("\n=== Download Run Complete ===")
    print(f"  Skipped (verified) : {stats['SKIP_VERIFIED']}")
    print(f"  Downloaded OK      : {stats['DOWNLOADED_OK']}")
    print(f"  Failed             : {stats['FAILED']}")
    print(f"  Full manifest state: {ok_cnt} verified / {miss_cnt} missing / {bad_cnt} corrupted")
    if stats["FAILED"] > 0 or bad_cnt > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
