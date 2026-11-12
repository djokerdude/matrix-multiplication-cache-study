# Cache-Aware Matrix Multiplication

A hands-on exploration of how **cache behavior and GPU parallelism** affect matrix multiplication performance — from a naive CPU implementation to Metal GPU kernels on Apple Silicon. Built as a supplement to my Computer Architecture course to develop intuition for memory hierarchy, spatial/temporal locality, and massively parallel execution.

---

## Table of Contents

- [Background](#background)
- [Algorithms](#algorithms)
- [Project Structure](#project-structure)
- [Build & Run](#build--run)
- [Results](#results)
- [Why Does Blocking Barely Beat ikj?](#why-does-blocking-barely-beat-ikj)
- [Known Issue: std::thread Race Condition at Small n](#known-issue-stdthread-race-condition-at-small-n)
- [Key Takeaways](#key-takeaways)

---

## Background

Matrix multiplication is an O(n³) operation — every element of the result requires a full dot product over a row and column. The naive `ijk` loop order is simple but accesses matrix B column-by-column in memory (column-major traversal of a row-major array), causing **cache misses on nearly every inner-loop access** at large matrix sizes.

This project benchmarks seven implementations to isolate the impact of:

- **Loop reordering** — change access patterns to be row-major (better spatial locality)
- **Cache blocking / tiling** — partition matrices into sub-blocks that fit in L1/L2 cache (better temporal locality)
- **CPU parallelism** — spread work across cores with `std::thread` and OpenMP
- **GPU parallelism** — thousands of concurrent shader threads via Apple Metal, exploiting threadgroup shared memory

---

## Algorithms

### CPU Methods

| Method | Key Idea |
|--------|----------|
| **Naive (ijk)** | Baseline triple nested loop. Inner loop walks column-major through B → frequent cache misses. |
| **Cache-Optimized (ikj)** | Reorders loops so the inner loop always strides row-major through B. Improves spatial locality. |
| **Blocked / Tiled** | Divides matrices into `blockSize × blockSize` tiles. Each tile fits in cache, enabling data reuse before eviction (temporal locality). |
| **std::thread Blocked** | Assigns disjoint row ranges to OS threads, each running the blocked kernel independently. |
| **OpenMP Blocked** | Same blocking strategy with `#pragma omp parallel for` — lower thread-creation overhead than manual `std::thread`. |

### GPU Methods (Metal)

| Method | Key Idea |
|--------|----------|
| **GPU Naive** | One shader thread per output element; computes the full dot product from global (device) memory. Massively parallel but bandwidth-bound. |
| **GPU Tiled** | Each threadgroup cooperatively loads a `TILE×TILE` sub-block of A and B into fast threadgroup shared memory before computing. Reduces global memory reads by a factor of `TILE`. |

**Default parameters:**

```
n          = 256, 512, 1024, 2048   // CPU benchmark sweeps all four
blockSize  = 64     // CPU tile size (tuned to ~L1 cache)
numThreads = 8      // thread count for std::thread and OpenMP
TILE       = 16     // GPU threadgroup tile size (2 KB of shared memory per group)
```

---

## Project Structure

```
matrix-multiplication-cache-study/
├── final_matrix_mult.cpp     # CPU benchmark: all five implementations + timing + correctness check
├── metal_matrix_mult.mm      # GPU benchmark: Metal host code (Objective-C++)
├── metal_shaders.metal       # Metal GPU kernels (MSL)
├── Makefile                  # Build rules for CPU and Metal targets
├── results/
│   └── speedup_vs_matrix_size.png   # CPU speedup chart across matrix sizes
└── .gitignore
```

---

## Build & Run

### Requirements

- **CPU benchmark:** Homebrew GCC with OpenMP (`brew install gcc`)
- **GPU benchmark:** Xcode with the Metal Toolchain component

  ```bash
  # If you get "missing Metal Toolchain":
  DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
    xcodebuild -downloadComponent MetalToolchain
  ```

### Build

```bash
make          # builds both: ./matrix_mult and ./metal_matrix_mult
make cpu      # CPU only
make metal    # GPU only
make clean    # removes binaries, .metallib, and CSV outputs
```

> **Note:** The Makefile defaults to `g++-15`. Adjust the `CXX` variable if your Homebrew GCC version differs (e.g., `g++-14`).

### Run

```bash
# CPU benchmark — sweeps n = 256, 512, 1024, 2048 with correctness verification
./matrix_mult

# GPU benchmark — sweeps n = 256, 512, 1024, 2048
./metal_matrix_mult
```

Both binaries write CSV output (`results.csv` and `metal_results.csv`) for further analysis.

---

## Results

> **Measurement conditions:** Apple M4, macOS 26.5.1 · 8 CPU threads · `srand(42)` (fixed seed, reproducible) · measured 2026-11-12

### CPU — speedup vs Naive at each matrix size

| Method | n=256 | n=512 | n=1024 | n=2048 |
|--------|-------|-------|--------|--------|
| **Naive (ijk)** | 21.7 ms · 1.0× | 179 ms · 1.0× | 1.85 s · 1.0× | 27.4 s · 1.0× |
| **Cache-Opt (ikj)** | 9.76 ms · 2.2× | 75.5 ms · 2.4× | 594 ms · 3.1× | 4.65 s · 5.9× |
| **Blocked (tile=64)** | 9.01 ms · 2.4× | 75.2 ms · 2.4× | 669 ms · 2.8× | 6.27 s · 4.4× |
| **std::thread (8)** | 1.95 ms · 11.1× | 13.7 ms · 13.0× | 166 ms · 11.1× | 1.56 s · 17.5× |
| **OpenMP (8)** | 3.27 ms · 6.6× | 14.3 ms · 12.5× | 192 ms · 9.6× | 1.60 s · 17.1× |

All optimized methods produce output that exactly matches the Naive reference (integer arithmetic, verified element-by-element).  
See [Bug Found by Correctness Testing](#bug-found-by-correctness-testing) for a race condition in an earlier version of `worker_blocked` that this sweep caught.

### GPU (Metal) — across matrix sizes

| Method | n=256 | n=512 | n=1024 | n=2048 | Speedup vs CPU Naive (n=2048) |
|--------|-------|-------|--------|--------|-------------------------------|
| GPU Naive | 0.82 ms | 4.49 ms | 12.0 ms | 56.8 ms | **~507×** |
| GPU Tiled | 1.31 ms | 3.56 ms | 5.65 ms | 34.0 ms | **~847×** |

### CPU speedup across matrix sizes

![Speedup vs Matrix Size](results/speedup_vs_matrix_size.png)

---

## Why Does Blocking Barely Beat ikj?

At n=2048, Cache-Opt (ikj) and Blocked are within ~1–2% of each other, and **the leading method varies between runs**. That instability is itself the answer: both methods hit the same wall.

**What both methods fix:** the naive ijk inner loop accesses `B[k][j]` for incrementing j — a column-major stride through a row-major array. Every access misses cache for large n. Both ikj and blocked make that inner-loop access sequential (row-major). That reorder is the dominant win: ~6× at n=2048.

**What blocking additionally provides:** explicit tiling loads a `blockSize × blockSize` sub-block of A and B into L1/L2 before computing partial sums, so the same data answers multiple outer-loop iterations (temporal locality). For flat `int[n*n]` storage, this would reduce global memory traffic by a factor of `blockSize`.

**Why blocking doesn't add much here — what the measurements support:**

1. **`vector<vector<int>>` row-pointer indirection.** Each row of A and B is a separately heap-allocated array. Within a tile, accessing `A[ii][kk..kk+B]` requires loading a row pointer for every new `ii` before fetching the actual data. This pointer chase happens at every tile-row boundary regardless of tile size, adding latency that a flat array avoids entirely.

2. **The ikj inner loop is already a prefetcher-perfect sequential scan.** For fixed k, `B[k][0..n-1]` is a single contiguous row of 8 KB (at n=2048, `int`). The M4's hardware prefetcher handles a single sequential stream extremely well. Blocking splits that stream into 32 segments of 256 B each — a more complex pattern that the prefetcher cannot predict as cleanly.

3. **Blocking's outer loops add overhead.** At n=2048 with blockSize=64, the blocked method runs 32³ = 32,768 outer tile iterations, each with min() boundary clamps and pointer fetches. That overhead partially cancels the temporal locality gain.

**Bottom line:** for `vector<vector<int>>` storage on a modern out-of-order CPU with aggressive hardware prefetching, ikj and blocked are functionally equivalent. If the matrix were stored as a flat `int[n*n]` array, blocking would show a consistent and larger advantage over plain ikj because the pointer-chasing overhead would disappear.

---

## Bug Found by Correctness Testing

Adding the element-by-element correctness check immediately caught a data race in `multiply_blocked_parallel` that was invisible during single-size runs at n=2048.

**The race.** `multiply_blocked_parallel` splits rows by passing `[startBlock, endBlock)` to each `worker_blocked` thread. Inside that function, `i_end` was computed as `min(ii + blockSize, n)` — bounded by the full matrix dimension, not by the thread's assigned row ceiling. When `n / numThreads < blockSize` (here: 256/8 = 32 < 64), thread 0's assigned range is rows [0, 32) but its `i` loop walked rows 0–63. Thread 1's assigned range is [32, 64) but its `i` loop also walked rows 32–95. Both threads wrote to rows 32–63 of C concurrently with no synchronization.

**How the check caught it.** Running the benchmark at n=256 (where the original code had only ever been tested at n=2048) produced a `FAIL` on the element-by-element comparison against the naive reference. The race doesn't fire at n≥512 because `n/numThreads = 512/8 = 64 = blockSize`, so each thread's row range exactly spans one tile and the overlap disappears.

**The fix.** One line in `worker_blocked` ([`final_matrix_mult.cpp:22`](final_matrix_mult.cpp)):

```diff
- int i_end = min(ii + blockSize, n);
+ int i_end = min(ii + blockSize, endBlock);
```

This bounds the tile's row range to the thread's assigned ceiling. `k_end` and `j_end` remain bounded by `n` because those dimensions are shared across all threads. After the fix, all five methods pass at all four matrix sizes.

---

## Key Takeaways

**1. Loop order unlocks most of the single-threaded gain.**
ikj reorders the inner loop to stride row-major through B, turning guaranteed cache misses into sequential prefetcher-friendly reads. At n=2048 this alone gives ~6× over naive.

**2. Blocking and ikj are equivalent for jagged-array storage.**
Explicit tiling provides marginal benefit over plain ikj here because `vector<vector<int>>`'s per-row pointer indirection adds latency at tile boundaries that offsets the temporal locality gain. Neither method consistently leads the other — the difference is within measurement noise.

**3. CPU parallelism is the biggest lever.**
OpenMP and std::thread both reach ~16–17× over naive at n=2048 with 8 threads — far exceeding any single-threaded optimization. Parallel scaling improves with matrix size as thread-spawn overhead becomes proportionally smaller.

**4. The GPU is in a different performance tier entirely.**
GPU Tiled at n=2048 finishes in 34 ms vs 28.8 s for CPU Naive — an **~847× speedup**. Even against the best CPU result (OpenMP at 1.65 s), the GPU is still **~49× faster**. The M4's unified memory architecture (zero CPU↔GPU copy penalty) makes short work of the matrix sizes this benchmark tests.

**5. GPU tiling crosses over around n=512.**
GPU Tiled is slower than GPU Naive at n=256 — threadgroup synchronization overhead dominates when the problem is small. It gains the upper hand at n=512 and delivers 2.1× over GPU Naive at n=1024.

**6. Testing at multiple sizes caught a concurrency bug.**
Running the correctness sweep at n=256 revealed a data race in `multiply_blocked_parallel` that was invisible at n=2048: the blocked worker's inner row loop was bounded by `n` instead of `endBlock`, so adjacent threads wrote to overlapping row ranges when `n/numThreads < blockSize`. A one-line fix resolved it; all methods now pass at all sizes.

---

*Built during my Computer Architecture course to connect memory hierarchy theory with measurable performance.*
