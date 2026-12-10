"""Official Geneformer-V2 median-normalized rank tokenizer with automatic HGNC <-> Ensembl resolution."""
import pickle
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple
import numpy as np
import scipy.sparse as sp


def load_geneformer_dicts(gf_base_dir: Path):
    d = Path(gf_base_dir) / "dicts"
    with open(d / "token_dictionary_gc104M.pkl", "rb") as f:
        tok_dict = pickle.load(f)
    with open(d / "gene_median_dictionary_gc104M.pkl", "rb") as f:
        med_dict = pickle.load(f)
    with open(d / "gene_name_id_dict_gc104M.pkl", "rb") as f:
        name2ens = pickle.load(f)
    with open(d / "ensembl_mapping_dict_gc104M.pkl", "rb") as f:
        ens_map = pickle.load(f)
    return tok_dict, med_dict, name2ens, ens_map


def resolve_gene_mapping(
    symbols: Sequence[str],
    ensembl_ids: Optional[Sequence[str]],
    gf_dicts: tuple,
) -> List[Tuple[int, int, float]]:
    """Map input gene symbols/Ensembl IDs -> list of (col_idx, token_id, median_expr)."""
    tok_dict, med_dict, name2ens, ens_map = gf_dicts
    mapped = []
    seen = set()
    for i, sym in enumerate(symbols):
        eid = None
        if ensembl_ids is not None:
            raw_e = str(ensembl_ids[i]).split(".")[0]
            if raw_e in tok_dict and raw_e in med_dict:
                eid = raw_e
            elif raw_e in ens_map and ens_map[raw_e] in tok_dict and ens_map[raw_e] in med_dict:
                eid = ens_map[raw_e]
        if eid is None and sym in name2ens:
            cand = name2ens[sym]
            if cand in tok_dict and cand in med_dict:
                eid = cand
            elif cand in ens_map and ens_map[cand] in tok_dict and ens_map[cand] in med_dict:
                eid = ens_map[cand]
        if eid is not None:
            tid = int(tok_dict[eid])
            if tid not in seen:
                seen.add(tid)
                mapped.append((i, tid, float(med_dict[eid])))
    return mapped


def tokenize_rank_value(
    X_linear,
    mapped: List[Tuple[int, int, float]],
    max_len: int = 1024,
    cls_id: int = 2,
    eos_id: int = 3,
) -> List[np.ndarray]:
    """Median-normalized rank-value encoding (platform-agnostic across 10x scRNA, Bulk RNA-seq & Microarray)."""
    col_idx = [m[0] for m in mapped]
    tok_arr = np.asarray([m[1] for m in mapped], dtype=np.int32)
    med_arr = np.asarray([m[2] for m in mapped], dtype=np.float64)
    is_sparse = sp.issparse(X_linear)
    X_sub = X_linear[:, col_idx]
    max_genes = max_len - 2
    seqs = []
    for i in range(X_linear.shape[0]):
        row = X_sub[i].toarray().ravel() if is_sparse else np.asarray(X_sub[i], dtype=np.float64).ravel()
        nz = np.nonzero(row > 0)[0]
        if len(nz) == 0:
            seqs.append(np.array([cls_id, eos_id], dtype=np.int32))
            continue
        vals = row[nz]
        norm_vals = (vals / max(float(vals.sum()), 1e-12) * 1e4) / med_arr[nz]
        order = np.argsort(-norm_vals)[:max_genes]
        ranked = tok_arr[nz[order]]
        seq = np.empty(len(ranked) + 2, dtype=np.int32)
        seq[0] = cls_id
        seq[1:-1] = ranked
        seq[-1] = eos_id
        seqs.append(seq)
    return seqs


def symbols_to_token_ids(genes: Iterable[str], gf_dicts: tuple) -> set:
    tok_dict, _, name2ens, ens_map = gf_dicts
    tset = set()
    for g in genes:
        if g in name2ens:
            e = name2ens[g]
            if e in tok_dict:
                tset.add(int(tok_dict[e]))
            elif e in ens_map and ens_map[e] in tok_dict:
                tset.add(int(tok_dict[ens_map[e]]))
    return tset
