"""Unified CPU/GPU Signaling Pathway & Cross-Modal CLIP Inference Engine."""
import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel
from peft import PeftModel

from .tokenizer import load_geneformer_dicts, resolve_gene_mapping, tokenize_rank_value, symbols_to_token_ids


class CrossModalCLIPTower(nn.Module):
    """Narrow-bottleneck cross-modal CLIP dual-tower (Signal Tower discarded at RNA-only inference)."""
    def __init__(self, d_rna: int, d_sig: int, hidden_dim: int = 128, clip_dim: int = 64, dropout: float = 0.35):
        super().__init__()
        self.rna_enc = nn.Sequential(
            nn.LayerNorm(d_rna), nn.Dropout(dropout), nn.Linear(d_rna, hidden_dim),
            nn.GELU(), nn.LayerNorm(hidden_dim), nn.Dropout(dropout * 0.7),
        )
        self.rna_clip = nn.Linear(hidden_dim, clip_dim)
        self.sig_dec = nn.Linear(hidden_dim, d_sig)
        self.sig_skip = nn.Linear(d_rna, d_sig)
        self.sig_enc = nn.Sequential(
            nn.LayerNorm(d_sig), nn.Dropout(dropout * 0.6), nn.Linear(d_sig, hidden_dim),
            nn.GELU(), nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, clip_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.12)))

    def forward_rna(self, x_rna: torch.Tensor):
        h = self.rna_enc(x_rna)
        u_rna = F.normalize(self.rna_clip(h), p=2, dim=-1)
        y_hat = self.sig_dec(h) + 0.25 * self.sig_skip(x_rna)
        return u_rna, y_hat


class SignalingInferenceEngine:
    """
    One-stop inference engine for deconfounded pathway scoring, cross-modal phospho/ATAC inference,
    and in silico gene perturbation on AnnData or Bulk expression DataFrames.

    Parameters
    ----------
    gf_base_dir : Path or str
        Path to local Geneformer-V2-104M pretrained weights & dicts/ directory.
    checkpoint_root : Path or str
        Project checkpoints/ directory containing phase2_cll_lora, phase2_mpn_lora, and phase3_clip.
    device : str
        'auto', 'cuda', or 'cpu'. Automatically uses bf16 + SDPA on CUDA and fp32 on CPU.
    """

    def __init__(
        self,
        gf_base_dir: Optional[Union[str, Path]] = None,
        checkpoint_root: Optional[Union[str, Path]] = None,
        device: str = "auto",
    ):
        self.gf_base_dir = self._resolve_gf_base_dir(gf_base_dir)
        env_ckpt = os.environ.get("SIGNALING_SCFM_CKPT_DIR")
        if checkpoint_root is not None:
            self.ckpt_root = Path(checkpoint_root)
        elif env_ckpt:
            self.ckpt_root = Path(env_ckpt)
        else:
            self.ckpt_root = Path(__file__).resolve().parent.parent / "checkpoints"
        if device == "auto":
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.use_bf16 = (self.device.type == "cuda")
        self.gf_dicts = load_geneformer_dicts(self.gf_base_dir)
        self._cache: Dict[str, tuple] = {}

    @staticmethod
    def _resolve_gf_base_dir(gf_base_dir: Optional[Union[str, Path]]) -> Path:
        if gf_base_dir is not None:
            p = Path(gf_base_dir)
            if p.exists():
                return p
            raise FileNotFoundError(f"Specified Geneformer-V2 directory does not exist: {p}")
        env_p = os.environ.get("SIGNALING_SCFM_GF_DIR")
        candidates = [
            Path(env_p) if env_p else None,
            Path(__file__).resolve().parent.parent / "models" / "Geneformer-V2-104M",
            Path.home() / "models" / "scfm" / "Geneformer-V2-104M",
            Path.home() / ".cache" / "signaling_scfm" / "Geneformer-V2-104M",
        ]
        for cand in candidates:
            if cand is not None and cand.exists():
                return cand
        raise FileNotFoundError(
            "Geneformer-V2-104M weights not found. Download from Hugging Face "
            "('ctheodoris/Geneformer') and pass gf_base_dir=... or set environment "
            "variable SIGNALING_SCFM_GF_DIR."
        )

    def _extract_input_matrix(self, data, layer: Optional[str] = None, is_log: bool = False):
        """Convert AnnData or pandas DataFrame (samples x genes) into (X_linear, sample_ids, gene_symbols, ensembl_ids)."""
        if isinstance(data, pd.DataFrame):
            X = data.values.astype(np.float32)
            if is_log:
                X = np.maximum(np.expm1(X), 0.0)
            return X, list(data.index.astype(str)), list(data.columns.astype(str)), None

        # AnnData
        if layer is not None and layer in data.layers:
            X = data.layers[layer]
        elif "counts" in data.layers:
            X = data.layers["counts"]
        elif "linear" in data.layers:
            X = data.layers["linear"]
        else:
            X = data.X
            if is_log or (not sp.issparse(X) and np.nanmax(X) < 30.0):
                X = np.maximum(np.expm1(np.asarray(X, dtype=np.float32)), 0.0)
        ens = data.var["ensembl_id"].astype(str).tolist() if "ensembl_id" in data.var.columns else None
        return X, list(data.obs_names.astype(str)), list(data.var_names.astype(str)), ens

    def _load_pathway_model(self, pathway: str):
        key = f"pathway_{pathway}"
        if key in self._cache:
            return self._cache[key]
        dtype = torch.bfloat16 if self.use_bf16 else torch.float32
        base = BertModel.from_pretrained(str(self.gf_base_dir), torch_dtype=dtype, attn_implementation="sdpa")

        if pathway == "bcr":
            cdir = self.ckpt_root / "phase2_cll_lora" / "geneformer_v2_cond_deconf"
            backbone = PeftModel.from_pretrained(base, str(cdir / "lora_adapter")).to(self.device).eval()
            hsd = torch.load(cdir / "task_heads.pt", map_location=self.device, weights_only=False)
            proj = nn.Sequential(nn.LayerNorm(768), nn.Dropout(0.15), nn.Linear(768, 128), nn.GELU(), nn.LayerNorm(128)).to(self.device)
            h1 = nn.Linear(128, 1).to(self.device)
            h2 = nn.Linear(128, 2).to(self.device)
            proj.load_state_dict(hsd["proj"]); h1.load_state_dict(hsd["bcr_head"]); h2.load_state_dict(hsd["branch_head"])
            proj.eval(); h1.eval(); h2.eval()
            pack = (backbone, proj, h1, h2)
        elif pathway == "jakstat":
            clean_cdir = self.ckpt_root / "gb_rigor" / "mpn_clean_prod"
            cdir = clean_cdir if (clean_cdir / "lora_adapter").exists() else (self.ckpt_root / "phase2_mpn_lora" / "geneformer_v2_mpn_stat5_stat1")
            backbone = PeftModel.from_pretrained(base, str(cdir / "lora_adapter")).to(self.device).eval()
            hsd = torch.load(cdir / "task_heads.pt", map_location=self.device, weights_only=False)
            proj = nn.Sequential(nn.LayerNorm(768), nn.Dropout(0.15), nn.Linear(768, 128), nn.GELU(), nn.LayerNorm(128)).to(self.device)
            h1 = nn.Linear(128, 1).to(self.device)
            h2 = nn.Linear(128, 1).to(self.device)
            proj.load_state_dict(hsd["proj"]); h1.load_state_dict(hsd["stat5_head"]); h2.load_state_dict(hsd["stat1_head"])
            proj.eval(); h1.eval(); h2.eval()
            pack = (backbone, proj, h1, h2)
        else:
            raise ValueError(f"Unsupported pathway '{pathway}'. Choose 'bcr' or 'jakstat'.")

        self._cache[key] = pack
        return pack

    def _load_clip_tower(self, ckpt_name: str):
        key = f"clip_{ckpt_name}"
        if key in self._cache:
            return self._cache[key]
        ck = torch.load(self.ckpt_root / "phase3_clip" / ckpt_name, map_location=self.device, weights_only=False)
        d_rna = int(ck["d_rna"]) if "d_rna" in ck else len(ck["sc_x_mean"])
        d_sig = int(ck["d_sig"]) if "d_sig" in ck else len(ck["sc_y_mean"])
        h_dim = int(ck["state_dict"]["rna_enc.2.weight"].shape[0])
        mdl = CrossModalCLIPTower(d_rna, d_sig, hidden_dim=h_dim).to(self.device)
        mdl.load_state_dict(ck["state_dict"]); mdl.eval()
        names = ck["sig_names"] if "sig_names" in ck else ck["target_names"]
        pack = (mdl, ck["sc_x_mean"], ck["sc_x_scale"], ck["sc_y_mean"], ck["sc_y_scale"], np.asarray(names, dtype=str))
        self._cache[key] = pack
        return pack

    @torch.no_grad()
    def _encode_seqs(self, backbone, seqs: List[np.ndarray], batch_size: int = 32, pad_id: int = 0) -> np.ndarray:
        n = len(seqs)
        emb = np.zeros((n, 768), dtype=np.float32)
        order = np.argsort([len(s) for s in seqs])
        for st in range(0, n, batch_size):
            ix = order[st:st + batch_size]
            batch = [seqs[j] for j in ix]
            max_l = max(len(s) for s in batch)
            inp = torch.full((len(batch), max_l), pad_id, dtype=torch.long, device=self.device)
            attn = torch.zeros((len(batch), max_l), dtype=torch.long, device=self.device)
            gm = torch.zeros((len(batch), max_l), dtype=torch.float32, device=self.device)
            for bi, s in enumerate(batch):
                L = len(s)
                inp[bi, :L] = torch.from_numpy(s.astype(np.int64))
                attn[bi, :L] = 1
                gm[bi, 1:L - 1] = 1.0 if L > 2 else 0.0
                if L <= 2:
                    gm[bi, 0] = 1.0
            if self.use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = backbone(input_ids=inp, attention_mask=attn, output_hidden_states=True)
            else:
                out = backbone(input_ids=inp, attention_mask=attn, output_hidden_states=True)
            h = out.hidden_states[-2].float()
            pooled = (h * gm.unsqueeze(-1)).sum(dim=1) / gm.sum(dim=1, keepdim=True).clamp(min=1.0)
            emb[ix] = pooled.cpu().numpy()
        return emb

    @torch.no_grad()
    def score_bcr(self, data, layer: Optional[str] = None, is_log: bool = False, batch_size: int = 32, return_embeddings: bool = False):
        """Infer deconfounded BCR Main Score + BTK/NF-kB & PI3K/AKT branch scores."""
        X_lin, sids, syms, ens = self._extract_input_matrix(data, layer=layer, is_log=is_log)
        mapped = resolve_gene_mapping(syms, ens, self.gf_dicts)
        seqs = tokenize_rank_value(X_lin, mapped, max_len=1024)
        backbone, proj, h_bcr, h_br = self._load_pathway_model("bcr")
        emb = self._encode_seqs(backbone, seqs, batch_size=batch_size)
        z = proj(torch.from_numpy(emb).to(self.device))
        bcr = h_bcr(z).squeeze(-1).cpu().numpy()
        br = h_br(z).cpu().numpy()
        df = pd.DataFrame({"bcr_score": bcr, "btk_nfkb_branch": br[:, 0], "pi3k_akt_branch": br[:, 1]}, index=sids)
        if return_embeddings:
            return df, emb, z.cpu().numpy()
        return df

    @torch.no_grad()
    def score_jakstat(self, data, layer: Optional[str] = None, is_log: bool = False, batch_size: int = 32, return_embeddings: bool = False):
        """Infer deconfounded orthogonal STAT5 (JAK2-proliferative) vs STAT1 (IFN-inflammatory) axis scores."""
        X_lin, sids, syms, ens = self._extract_input_matrix(data, layer=layer, is_log=is_log)
        mapped = resolve_gene_mapping(syms, ens, self.gf_dicts)
        seqs = tokenize_rank_value(X_lin, mapped, max_len=1024)
        backbone, proj, h_s5, h_s1 = self._load_pathway_model("jakstat")
        emb = self._encode_seqs(backbone, seqs, batch_size=batch_size)
        z = proj(torch.from_numpy(emb).to(self.device))
        s5 = h_s5(z).squeeze(-1).cpu().numpy()
        s1 = h_s1(z).squeeze(-1).cpu().numpy()
        df = pd.DataFrame({"stat5_axis": s5, "stat1_ifn_axis": s1, "stat5_minus_stat1": s5 - s1}, index=sids)
        if return_embeddings:
            return df, emb, z.cpu().numpy()
        return df

    @torch.no_grad()
    def predict_phospho(self, data, tower: str = "heme155", layer: Optional[str] = None, is_log: bool = False, batch_size: int = 32) -> pd.DataFrame:
        """RNA-only zero-shot cross-modal inference of 55 phospho-sites + 8 signaling kinases via Phase 3 CLIP Tower."""
        df_bcr, emb, z = self.score_bcr(data, layer=layer, is_log=is_log, batch_size=batch_size, return_embeddings=True)
        fn = "ccle_heme_rppa_phospho_clip_gf_p2.pt" if tower == "heme155" else "ccle_rppa_phospho_clip_gf_p2.pt"
        mdl, xm, xs, ym, ys, names = self._load_clip_tower(fn)
        X_cat = np.hstack([emb, z])
        Xs = ((X_cat - xm) / np.where(xs > 1e-8, xs, 1.0)).astype(np.float32)
        _, y_hat_s = mdl.forward_rna(torch.from_numpy(Xs).to(self.device))
        y_hat = y_hat_s.cpu().numpy() * ys + ym
        out = pd.DataFrame(y_hat, index=df_bcr.index, columns=names)
        return out

    @torch.no_grad()
    def predict_atac(self, data, layer: Optional[str] = None, is_log: bool = False, batch_size: int = 32, group_col: Optional[str] = None) -> pd.DataFrame:
        """RNA-only prediction of CLL ATAC_BCR_Open_Index & 16 epigenomic modules (uses embedding-space metacell pooling if group_col set)."""
        df_bcr, emb, z = self.score_bcr(data, layer=layer, is_log=is_log, batch_size=batch_size, return_embeddings=True)
        mdl, xm, xs, ym, ys, names = self._load_clip_tower("cll_atac_clip_gf_p2.pt")
        if group_col is not None and hasattr(data, "obs") and group_col in data.obs.columns:
            # Native single-cell embedding-space aggregation (avoids rank-tokenization UMI-crossover!)
            grps = data.obs[group_col].astype(str).values
            uniq = sorted(np.unique(grps))
            emb_g = np.vstack([emb[grps == u].mean(axis=0) for u in uniq])
            z_g = np.vstack([z[grps == u].mean(axis=0) for u in uniq])
            X_cat = np.hstack([emb_g, z_g]); idx = uniq
        else:
            X_cat = np.hstack([emb, z]); idx = df_bcr.index
        Xs = ((X_cat - xm) / np.where(xs > 1e-8, xs, 1.0)).astype(np.float32)
        _, y_hat_s = mdl.forward_rna(torch.from_numpy(Xs).to(self.device))
        y_hat = y_hat_s.cpu().numpy() * ys + ym
        return pd.DataFrame(y_hat, index=idx, columns=names)

    @torch.no_grad()
    def in_silico_knockdown(self, data, genes: Iterable[str], pathway: str = "bcr", mode: str = "mask", layer: Optional[str] = None, is_log: bool = False, batch_size: int = 32) -> Dict[str, object]:
        """Simulate in silico gene knockdown via length- & position-preserving in-place <mask> ablation (default), rank_shift, or legacy delete."""
        X_lin, sids, syms, ens = self._extract_input_matrix(data, layer=layer, is_log=is_log)
        mapped = resolve_gene_mapping(syms, ens, self.gf_dicts)
        seqs_wt = tokenize_rank_value(X_lin, mapped, max_len=1024)
        tset = symbols_to_token_ids(genes, self.gf_dicts)
        mask_id = int(self.gf_dicts[0].get("<mask>", 1))
        if mode == "mask":
            seqs_ko = [
                np.array([s[0]] + [mask_id if int(t) in tset else int(t) for t in s[1:-1]] + [s[-1]], dtype=np.int32)
                for s in seqs_wt
            ]
        elif mode == "rank_shift":
            seqs_ko = [
                np.array([s[0]] + [t for t in s[1:-1] if int(t) not in tset] + [t for t in s[1:-1] if int(t) in tset] + [s[-1]], dtype=np.int32)
                for s in seqs_wt
            ]
        else:
            seqs_ko = [np.array([s[0]] + [t for t in s[1:-1] if int(t) not in tset] + [s[-1]], dtype=np.int32) for s in seqs_wt]

        backbone, proj, h1, h2 = self._load_pathway_model(pathway)
        e_wt = self._encode_seqs(backbone, seqs_wt, batch_size=batch_size)
        e_ko = self._encode_seqs(backbone, seqs_ko, batch_size=batch_size)
        z_wt = proj(torch.from_numpy(e_wt).to(self.device))
        z_ko = proj(torch.from_numpy(e_ko).to(self.device))
        s_wt = h1(z_wt).squeeze(-1).cpu().numpy()
        s_ko = h1(z_ko).squeeze(-1).cpu().numpy()
        return {
            "pathway": pathway,
            "mode": mode,
            "genes_requested": list(genes),
            "n_tokens_matched": len(tset),
            "mean_tokens_perturbed": float(np.mean([sum(1 for t in s[1:-1] if int(t) in tset) for s in seqs_wt])),
            "delta_score_mean": float(np.mean(s_ko - s_wt)),
            "delta_score_per_sample": pd.Series(s_ko - s_wt, index=sids),
            "delta_emb_L11": (e_ko - e_wt).mean(axis=0),
            "delta_z_path": (z_ko - z_wt).cpu().numpy().mean(axis=0),
        }
