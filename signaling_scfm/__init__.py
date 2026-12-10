"""
signaling_scfm: Deconfounded scFM LoRA + Cross-Modal CLIP Signaling Inference Toolkit.

Supports AnnData (single-cell & pseudobulk) or pandas DataFrame (bulk RNA-seq / microarray)
on both consumer GPUs (bf16 + SDPA) and standard CPUs (fp32).
"""
from .engine import SignalingInferenceEngine, CrossModalCLIPTower

__version__ = "0.1.0"
__all__ = ["SignalingInferenceEngine", "CrossModalCLIPTower", "__version__"]
