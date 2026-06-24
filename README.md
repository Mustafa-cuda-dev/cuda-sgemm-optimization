# CUDA SGEMM Optimization: Naive vs Shared-Memory Tiled Matrix Multiplication

**By:** Sana Ul Mustafa Qadri  
**Hardware:** Tesla T4 (sm_75, 40 SMs, 320 GB/s HBM)  
**Language:** CUDA C++ (C++17), portable CC 7.0+  
**Status:** Completed — Compiled, Tested, Profiler-Analyzed

---

## Project Summary

Implemented and optimized a CUDA SGEMM kernel (C = A x B, float32) from a naive global-memory baseline to a shared-memory tiled implementation. Performed full correctness audit (13-category checklist), performance audit with roofline analysis, and root cause analysis explaining why the measured speedup differed from the theoretical prediction.

**Key result:** Tiled kernel achieved **393.86 GFLOP/s** vs naive's **335.50 GFLOP/s** at N=2048 — but more importantly, identified *why* the speedup was 1.17x instead of the theoretically expected 32x, through roofline modeling and barrier analysis.

---

## Problem Statement

Matrix multiplication (GEMM) is the core operation in deep learning training and inference. On GPU hardware, naive implementations leave most of the device's compute and memory bandwidth unused. The goal was to:

1. Implement a correct naive CUDA kernel (baseline)
2. Optimize using shared-memory tiling to increase arithmetic intensity
3. Verify correctness rigorously (not just "output looks right")
4. Analyze performance using roofline model on real hardware
5. Explain the gap between theoretical and measured speedup

---

## Performance Results

### Measured on Tesla T4 (sm_75, 40 SMs)

| N | Naive | Tiled | Speedup |
|---|-------|-------|---------|
| 512 | 275.35 GFLOP/s | 350.56 GFLOP/s | 1.27x |
| 1024 | 332.88 GFLOP/s | 389.39 GFLOP/s | 1.17x |
| 2048 | 335.50 GFLOP/s | 393.86 GFLOP/s | 1.17x |

### Compiler Statistics (ptxas -v, sm_75)

| Kernel | Registers/thread | Shared Memory | Spills |
|--------|-----------------|---------------|--------|
| Naive | 58 | 0 bytes | 0 |
| Tiled | 62 | 8,192 bytes | 0 |

---

## Correctness Verification

All sizes tested: 512x512, 1024x1024, 2048x2048 — **PASS (0 mismatches)** on all.

Full 13-category correctness audit completed — no Tier 0 or Tier 1 issues found.

---

## Performance Analysis — Why 1.17x Instead of 32x?

### Roofline Model (T4)
T4 Ridge Point = 8,100 GFLOP/s / 320 GB/s = 25.3 FLOPs/byte
Kernel    Structural AI     BW Ceiling      Measured
Naive     0.25 FLOPs/byte    80 GFLOP/s     332.88 GFLOP/s  (4.2x above ceiling)
Tiled     8.0 FLOPs/byte  2,560 GFLOP/s     393.86 GFLOP/s  (far below ceiling)
### Root Cause 1: Naive Benefits from L2 Cache Reuse

Naive measured 332 GFLOP/s — 4.2x above its own structural ceiling of 80 GFLOP/s. The warp broadcast pattern on A (all 32 threads read same address) and T4's 4MB L2 cache absorb most HBM traffic. Effective AI of naive is greater than 1.0 FLOPs/byte at HBM — not 0.25 as the structural model predicts.

### Root Cause 2: Synchronized Barriers Eliminate Latency Hiding

Tiled used only 49.2 GB/s of 320 GB/s peak HBM (15.4%) — it is latency-bound, not bandwidth-bound. After every syncthreads(), all 32 warps simultaneously stall waiting for HBM loads. The compute phase (32 FMA instructions = ~32 cycles) is 6-12x shorter than HBM latency (~200-400 cycles), so the block cannot hide the stall.

### Fix Direction (Future Work)

Thread coarsening — 2 output elements per thread, 16x32 block:
- Doubles compute phase to 64 FMA instructions per tile
- Allows multiple blocks per SM, restoring latency hiding
- Register impact: [NEEDS PROFILING]

---

## Key Learnings

1. **Structural roofline does not equal actual behavior** — Hardware L2 cache can close the gap between naive and optimized before shared memory staging helps
2. **Synchronized barriers destroy latency hiding** — All warps stall together, leaving the SM scheduler nothing to switch to
3. **Correctness testing requires rigor** — Float32 non-associativity, integer overflow at large N, and unenforced launch invariants are real issues
4. **Explaining results matters more than the number** — Understanding why 1.17x and not 32x points directly to the next optimization

---

## Files

| File | Description |
|------|-------------|
| `matmul_fixed.cu` | Complete CUDA source — naive + tiled kernels, host code, timing harness |
| `portfolio_case_study.md` | Detailed case study with full analysis |

---

## Tech Stack

CUDA C++ · C++17 · nvcc · cudaEvent timing · ptxas -v · Roofline Model · Tesla T4 (sm_75)
