# CUDA SGEMM Optimization: Naive vs Shared-Memory Tiled Matrix Multiplication

**By:** Sana Ul Mustafa Qadri  
**Hardware:** Tesla T4 (sm_75, 40 SMs, 320 GB/s HBM)  
**Language:** CUDA C++ (C++17), portable CC 7.0+  
**Status:** ✅ Completed — Compiled, Tested, Profiler-Analyzed

---

## Project Summary

Implemented and optimized a CUDA SGEMM kernel (C = A × B, float32) from a 
naive global-memory baseline to a shared-memory tiled implementation. 
Performed full correctness audit (13-category checklist), performance audit 
with roofline analysis, and root cause analysis explaining why the measured 
speedup differed from the theoretical prediction.

**Key result:** Tiled kernel achieved **393.86 GFLOP/s** vs naive's 
**335.50 GFLOP/s** at N=2048 — but more importantly, identified *why* the 
speedup was 1.17x instead of the theoretically expected ~32x, through 
roofline modeling and barrier analysis.

---

## Problem Statement

Matrix multiplication (GEMM) is the core operation in deep learning training 
and inference. On GPU hardware, naive implementations leave most of the 
device's compute and memory bandwidth unused. The goal was to:

1. Implement a correct naive CUDA kernel (baseline)
2. Optimize using shared-memory tiling to increase arithmetic intensity
3. Verify correctness rigorously (not just "output looks right")
4. Analyze performance using roofline model on real hardware
5. Explain the gap between theoretical and measured speedup

---

## Implementation

### Kernel 1 — Naive (Baseline)

Each thread computes one output element C[row][col] by iterating over the 
full K dimension directly from global memory.

```cuda
__global__ void matMulNaive(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C, int N)
{
    size_t row = blockIdx.y * blockDim.y + threadIdx.y;
    size_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k)
        sum += A[row * N + k] * B[k * N + col];
    C[row * N + col] = sum;
}
```

**Design decisions:**
- `size_t` for row/col (not `int`) — prevents signed integer overflow at 
  N > 46,341, which fits within T4/H100 memory budgets
- `__restrict__` on all pointers — enables compiler to assume no aliasing, 
  allows better instruction scheduling

### Kernel 2 — Tiled Shared Memory (Optimized)

Each thread block cooperatively loads 32×32 tiles of A and B into shared 
memory, reusing each element TILE_WIDTH=32 times before moving to the next 
tile. Uses 4 independent accumulators to break the single FMA dependency chain.

```cuda
__global__ void matMulTiled(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C, int N)
{
    __shared__ float As[TILE_WIDTH][TILE_WIDTH];
    __shared__ float Bs[TILE_WIDTH][TILE_WIDTH];

    int tx = threadIdx.x, ty = threadIdx.y;
    size_t row = blockIdx.y * TILE_WIDTH + ty;
    size_t col = blockIdx.x * TILE_WIDTH + tx;

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    int numTiles = (N + TILE_WIDTH - 1) / TILE_WIDTH;

    for (int t = 0; t < numTiles; ++t) {
        size_t aCol = t * TILE_WIDTH + tx;
        size_t bRow = t * TILE_WIDTH + ty;

        As[ty][tx] = (row < N && aCol < N) ? A[row * N + aCol] : 0.0f;
        Bs[ty][tx] = (bRow < N && col  < N) ? B[bRow * N + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE_WIDTH; k += 4) {
            sum0 += As[ty][k]   * Bs[k][tx];
            sum1 += As[ty][k+1] * Bs[k+1][tx];
            sum2 += As[ty][k+2] * Bs[k+2][tx];
            sum3 += As[ty][k+3] * Bs[k+3][tx];
        }
        __syncthreads();
    }

    float sum = sum0 + sum1 + sum2 + sum3;
    if (row < N && col < N)
        C[row * N + col] = sum;
}
```

**Design decisions:**
- **Boundary handling via zero-padding** (not early return) — ensures all 
  threads reach `__syncthreads()` on every tile, preventing deadlock for 
  N not divisible by TILE_WIDTH
- **4 independent accumulators** — breaks 32-deep FMA dependency chain, 
  allowing the SM to issue FMAs from different chains back-to-back
- **`#pragma unroll`** on compile-time-bounded loop — compiler fully unrolls 
  8 iterations (TILE_WIDTH=32, stride=4), zero runtime branch overhead

---

## Correctness Verification

### Methodology
GPU output compared against single-threaded CPU reference using 
combined absolute + relative tolerance:

```
|gpu[i] - ref[i]| ≤ absTol + relTol × |ref[i]|
absTol = 1e-2,  relTol = 1e-3
```

Tolerance-based (not exact equality) because tiled kernel's summation order 
differs from CPU's linear k-loop — float32 addition is not associative, 
producing expected small rounding differences that are not bugs.

### Results

| Size | Naive | Tiled |
|------|-------|-------|
| 512×512 | ✅ PASS (0/262,144 mismatches) | ✅ PASS (0/262,144 mismatches) |
| 1024×1024 | ✅ PASS (0/1,048,576 mismatches) | ✅ PASS (0/1,048,576 mismatches) |
| 2048×2048 | ✅ PASS (0/4,194,304 mismatches) | ✅ PASS (0/4,194,304 mismatches) |

### Audit Summary (13-Category Correctness Checklist)

| Category | Status |
|----------|--------|
| OOB global memory access | ✅ No issue — boundary ternaries correct |
| Races on shared memory | ✅ No issue — write-all-then-sync pattern |
| Divergent barrier / deadlock | ✅ No issue — uniform loop trip count |
| Uninitialized shared memory | ✅ No issue — all elements written before read |
| Integer overflow | ✅ Fixed — `size_t` promotion applied |
| Architecture-dependent constructs | ✅ N/A — plain CUDA cores only |
| Warp primitive masks | ✅ N/A — no shuffle/ballot used |
| Memory ordering / fence scope | ✅ N/A — no inter-block communication |
| Async error surfacing | ✅ Noted — attribution gap only, not missed errors |
| Cross-kernel seam | ✅ No issue — single stream, sequential |
| Pointer aliasing | ✅ No issue — `__restrict__` on all pointers |
| Numerical correctness | ✅ No issue — tolerance-based verify correct |
| Latent coupling bugs | ✅ No issue — TILE_WIDTH used consistently |

**Result: No Tier 0 or Tier 1 (launch-blocking or state-corruption) issues found.**

---

## Performance Results

### Measured on Tesla T4 (sm_75, 40 SMs)

| N | Naive | Tiled | Speedup |
|---|-------|-------|---------|
| 512 | 275.35 GFLOP/s | 350.56 GFLOP/s | 1.27x |
| 1024 | 332.88 GFLOP/s | 389.39 GFLOP/s | 1.17x |
| 2048 | 335.50 GFLOP/s | **393.86 GFLOP/s** | **1.17x** |

### Compiler Statistics (ptxas -v, sm_75)

| Kernel | Registers/thread | Shared Memory | Spills |
|--------|-----------------|---------------|--------|
| Naive | 58 | 0 bytes | 0 |
| Tiled | 62 | 8,192 bytes | 0 |

Zero spill stores/loads confirmed — register budget managed within hardware 
limits without compiler-forced register spilling.

---

## Performance Analysis — Why 1.17x Instead of ~32x?

This is the most important part of the project. The structural arithmetic 
intensity improvement is 32x (0.25 → 8.0 FLOPs/byte), but measured speedup 
is only 1.17x. Understanding why required roofline analysis and barrier 
behavior modeling.

### Roofline Model (T4)

```
T4 Ridge Point = 8,100 GFLOP/s ÷ 320 GB/s = 25.3 FLOPs/byte

Kernel          Structural AI    BW Ceiling       Measured
Naive           0.25 FLOPs/byte   80 GFLOP/s      332.88 GFLOP/s ← 4.2x ABOVE ceiling
Tiled           8.0 FLOPs/byte  2,560 GFLOP/s     393.86 GFLOP/s ← far below ceiling
```

### Root Cause 1: Naive Benefits from L2 Cache Reuse

The structural roofline predicts naive's ceiling at 80 GFLOP/s, but it 
measured 332 GFLOP/s — **4.2x above its own structural ceiling**. This is 
not an error. The structural model assumes every memory access hits HBM; 
in reality:

- `A[row * N + k]` — all 32 threads in a warp share the same `row` value, 
  so this is a **broadcast**: 1 memory transaction for 32 threads instead of 32
- A's row (8 KB at N=2048) partially persists in L2 cache across the k-loop
- T4's 4MB L2 cache absorbs much of the "global memory" traffic

**Effective AI of naive ≥ 332.88 / 320 = 1.04 FLOPs/byte at HBM** — 4x 
higher than structural prediction. The gap that tiled was supposed to close 
was already 80% closed by the hardware cache.

### Root Cause 2: Synchronized Barriers Eliminate Latency Hiding

Tiled used only 49.2 GB/s of 320 GB/s peak HBM (15.4%) and 4.9% of peak 
FP32 compute. This means tiled is not bandwidth-bound or compute-bound — 
it is **latency-bound**.

After every `__syncthreads()`, all 32 warps in the block simultaneously 
issue the next tile's global loads. The SM has **zero unsynchronized warps** 
to schedule during the ~200-400 cycle HBM round-trip. The entire block 
stalls collectively.

```
Compute phase:  32 FMA instructions ≈  32 cycles
HBM load latency:                    ≈ 200-400 cycles
Ratio: compute covers only 8-16% of load latency
```

The tiled kernel cannot hide memory latency because there is nothing to 
hide it behind — all warps are synchronized and stalled together.

### Fix Direction (Not Implemented — Future Work)

**Thread coarsening (2 output elements per thread):**
- Block becomes 16×32 = 512 threads (half the current 1,024)
- Compute phase doubles to 64 FMA instructions per tile
- Multiple blocks can now run per SM (register-dependent — needs profiling)
- SM scheduler can switch to unsynchronized warps from other blocks during stalls
- Expected improvement: [NEEDS PROFILING — compile at 16×32 first]

---

## Key Learnings

1. **Structural roofline ≠ actual behavior** — Hardware caches (L2) can 
   close the gap between naive and optimized long before shared memory 
   staging gets a chance to help

2. **Synchronized barriers are a double-edged sword** — `__syncthreads()` 
   ensures correctness but destroys the SM scheduler's ability to hide 
   latency by keeping all warps at the same program point

3. **"Pass" in correctness testing ≠ "no bugs"** — Float32 non-associativity, 
   integer overflow at large N, and unenforced launch invariants are all 
   real issues that only appear under specific conditions or at production scale

4. **Measuring is not enough — explaining matters** — The 1.17x speedup number 
   is less valuable than understanding *why* it is 1.17x and not 32x. That 
   understanding points directly to the next optimization (thread coarsening)

---

## Files

| File | Description |
|------|-------------|
| `matmul_fixed.cu` | Complete CUDA source — naive + tiled kernels, host code, timing harness |
| `Makefile` | Build system — `sm_90` default, one-line change for other architectures |
| `ANALYSIS.md` | Structural arithmetic intensity derivation, Nsight Compute metric table |

---

## Tech Stack

`CUDA C++` · `C++17` · `nvcc` · `cudaEvent` timing · `ptxas -v` · 
Roofline Model · Tesla T4 (sm_75)

