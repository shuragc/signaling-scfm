"""Smoke test for RTX 5090 (Blackwell sm_120) PyTorch CUDA 12.8+ bf16 and native SDPA."""
import time
import torch
import torch.nn.functional as F

print("=== PyTorch & GPU Environment Check ===")
print(f"PyTorch version : {torch.__version__}")
print(f"CUDA build      : {torch.version.cuda}")
print(f"cuDNN version   : {torch.backends.cudnn.version()}")
print(f"CUDA available  : {torch.cuda.is_available()}")
assert torch.cuda.is_available(), "CUDA is NOT available!"

dev = torch.device("cuda:0")
props = torch.cuda.get_device_properties(0)
cap = torch.cuda.get_device_capability(0)
print(f"GPU Name        : {props.name}")
print(f"Compute Cap     : sm_{cap[0]}{cap[1]}")
print(f"VRAM Total      : {props.total_memory / (1024**3):.2f} GB")
print(f"BF16 supported  : {torch.cuda.is_bf16_supported()}")

# Test bf16 GEMM
a = torch.randn(2048, 2048, device=dev, dtype=torch.bfloat16)
b = torch.randn(2048, 2048, device=dev, dtype=torch.bfloat16)
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(10):
    c = a @ b
torch.cuda.synchronize()
dt = (time.perf_counter() - t0) / 10 * 1000
print(f"BF16 MatMul (2048x2048): OK ({dt:.3f} ms/iter, finite={torch.isfinite(c).all().item()})")

# Test native SDPA (PyTorch Flash/Efficient/Math backends) simulating scFM Transformer (B=16, H=8, L=2048, D=64)
q = torch.randn(16, 8, 2048, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
k = torch.randn_like(q, requires_grad=True)
v = torch.randn_like(q, requires_grad=True)
torch.cuda.synchronize()
t0 = time.perf_counter()
out = F.scaled_dot_product_attention(q, k, v)
loss = out.sum()
loss.backward()
torch.cuda.synchronize()
dt_sdpa = (time.perf_counter() - t0) * 1000
peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
print(f"Native SDPA bf16 fwd+bwd (B=16, H=8, L=2048, D=64): OK ({dt_sdpa:.2f} ms, peak VRAM={peak_gb:.2f} GB, finite={torch.isfinite(out).all().item()})")

# Check which SDPA backends are available on sm_120
for name, flag in [
    ("FLASH_ATTENTION", torch.nn.attention.SDPBackend.FLASH_ATTENTION),
    ("EFFICIENT_ATTENTION", torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION),
    ("CUDNN_ATTENTION", torch.nn.attention.SDPBackend.CUDNN_ATTENTION),
    ("MATH", torch.nn.attention.SDPBackend.MATH),
]:
    try:
        with torch.nn.attention.sdpa_kernel(flag):
            y = F.scaled_dot_product_attention(q.detach(), k.detach(), v.detach())
        torch.cuda.synchronize()
        print(f"  SDPA backend {name:20s}: PASS (shape={tuple(y.shape)})")
    except Exception as e:
        print(f"  SDPA backend {name:20s}: UNAVAILABLE ({type(e).__name__}: {str(e)[:80]})")

print("=== RTX 5090 bf16 + SDPA VERIFICATION PASSED ===")
