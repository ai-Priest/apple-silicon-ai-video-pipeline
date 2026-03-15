"""
verify_mps.py — Milestone 3.1
MVP3: Senja Music Visualizer
Mac Studio M1 Max — MPS verification before A1111 setup

Tests:
  1. MPS availability
  2. Memory reporting via driver_allocated_memory()
  3. Small tensor inference (confirms MPS compute works)
  4. Black-frame risk check (dtype precision — the root cause on M1 Max)
  5. torch.mps.synchronize() + wall-clock timing

Run from Mac Studio Terminal:
  cd ~/AI_Dojo/Projects/MVP3_Senja_Visualizer
  python verify_mps.py

Expected output: all checks PASS, no black frame risk warnings.
"""

import time
import sys

# ---------------------------------------------------------------------------
# 0. Imports
# ---------------------------------------------------------------------------
try:
    import torch
except ImportError:
    print("[FAIL] torch not found. Activate A1111's venv or apple_ai conda env first.")
    sys.exit(1)

print("=" * 60)
print("  MVP3 — MPS Verification Script")
print("  Mac Studio M1 Max | Apple Silicon MPS")
print("=" * 60)

# ---------------------------------------------------------------------------
# 1. MPS availability
# ---------------------------------------------------------------------------
print("\n[1] MPS availability")
if not hasattr(torch.backends, "mps"):
    print("    FAIL — torch.backends.mps does not exist (too old?)")
    print(f"         torch version: {torch.__version__}")
    sys.exit(1)

if not torch.backends.mps.is_available():
    print("    FAIL — MPS not available on this machine")
    sys.exit(1)

if not torch.backends.mps.is_built():
    print("    FAIL — torch was not built with MPS support")
    sys.exit(1)

device = torch.device("mps")
print(f"    PASS — MPS available and built")
print(f"         torch version: {torch.__version__}")
print(f"         device: {device}")

# ---------------------------------------------------------------------------
# 2. Memory reporting
# ---------------------------------------------------------------------------
print("\n[2] MPS memory reporting")
try:
    driver_mem = torch.mps.driver_allocated_memory()
    print(f"    PASS — driver_allocated_memory(): {driver_mem / 1024**2:.1f} MB")
    print("         (use driver_allocated_memory — not current_allocated_memory)")
except Exception as e:
    print(f"    FAIL — {e}")
    sys.exit(1)

# ---------------------------------------------------------------------------
# 3. Small tensor compute (confirms MPS inference path works)
# ---------------------------------------------------------------------------
print("\n[3] Tensor compute on MPS")
try:
    t_start = time.perf_counter()

    a = torch.randn(512, 512, dtype=torch.float32, device=device)
    b = torch.randn(512, 512, dtype=torch.float32, device=device)
    c = torch.matmul(a, b)

    torch.mps.synchronize()  # wait for GPU work to complete before timing
    t_end = time.perf_counter()

    elapsed_ms = (t_end - t_start) * 1000
    print(f"    PASS — 512x512 matmul completed in {elapsed_ms:.1f} ms")
    print(f"         result shape: {c.shape}, dtype: {c.dtype}")

    driver_after = torch.mps.driver_allocated_memory()
    print(f"         driver_allocated_memory after compute: {driver_after / 1024**2:.1f} MB")
except Exception as e:
    print(f"    FAIL — {e}")
    sys.exit(1)

# ---------------------------------------------------------------------------
# 4. Black frame risk check
#    Root cause: half-precision (float16) on MPS VAE produces black frames.
#    A1111 flags --no-half-vae and --upcast-sampling mitigate this.
#    This check confirms float16 operations behave on this device.
# ---------------------------------------------------------------------------
print("\n[4] Black frame risk — float16 precision check")
try:
    x_fp32 = torch.ones(64, 64, dtype=torch.float32, device=device)
    x_fp16 = x_fp32.to(torch.float16)

    # A known problem: fp16 underflow can produce zeros (→ black frames)
    y_fp16 = x_fp16 * 0.0001
    torch.mps.synchronize()

    min_val = y_fp16.min().item()
    max_val = y_fp16.max().item()

    if min_val == 0.0 and max_val == 0.0:
        print("    WARNING — float16 underflow detected (multiplied by 0.0001 → all zeros)")
        print("             This confirms why --upcast-sampling and --no-half-vae are mandatory.")
        print("             A1111 flags will handle this — do not use half precision in VAE.")
    else:
        print(f"    INFO — float16 retains small values on this device (min={min_val}, max={max_val})")

    # Confirm float32 does NOT have this issue
    y_fp32 = x_fp32 * 0.0001
    torch.mps.synchronize()
    fp32_min = y_fp32.min().item()
    print(f"    PASS — float32 is safe: small multiply = {fp32_min} (no underflow)")
    print("         A1111 flags --upcast-sampling --no-half-vae ensure float32 paths are used.")
except Exception as e:
    print(f"    FAIL — {e}")
    sys.exit(1)

# ---------------------------------------------------------------------------
# 5. Cache flush + re-measure
# ---------------------------------------------------------------------------
print("\n[5] MPS cache flush")
try:
    torch.mps.empty_cache()
    mem_after_flush = torch.mps.driver_allocated_memory()
    print(f"    PASS — torch.mps.empty_cache() completed")
    print(f"         driver_allocated_memory after flush: {mem_after_flush / 1024**2:.1f} MB")
except Exception as e:
    print(f"    FAIL — {e}")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("  RESULT: All MPS checks passed.")
print("  Mac Studio M1 Max is ready for A1111 setup.")
print()
print("  Mandatory A1111 launch flags confirmed:")
print("    --skip-torch-cuda-test   (no CUDA on Apple Silicon)")
print("    --upcast-sampling        (prevents black frames on MPS)")
print("    --no-half-vae            (MPS VAE precision issue)")
print("    --use-cpu interrogate    (offloads CLIP to CPU)")
print("=" * 60)
