# Cache-Aware Matrix Multiplication

A hands-on exploration of how **cache behavior and GPU parallelism** affect matrix multiplication performance — from a naive CPU implementation to Metal GPU kernels on Apple Silicon. Built as a supplement to my Computer Architecture course to develop intuition for memory hierarchy, spatial/temporal locality, and massively parallel execution.

---

## Table of Contents

- [Background](#background)
- [Algorithms](#algorithms)
- [Project Structure](#project-structure)
- [Build & Run](#build--run)
- [Results](#results)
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
| **Cache-Optimized (ikj)** | Reorders loops so the inner loop always strides row-major through B. Dramatically improves spatial locality. |
| **Blocked / Tiled** | Divides matrices into `blockSize × blockSize` tiles. Each tile fits in cache, enabling data reuse before eviction (temporal locality). |
| **std::thread Blocked** | Assigns disjoint row-block ranges to OS threads, each running the blocked kernel independently. |
| **OpenMP Blocked** | Same blocking strategy with `#pragma omp parallel for` — lower thread-creation overhead than manual `std::thread`. |

### GPU Methods (Metal)

| Method | Key Idea |
|--------|----------|
| **GPU Naive** | One shader thread per output element; computes the full dot product from global (device) memory. Massively parallel but bandwidth-bound. |
| **GPU Tiled** | Each threadgroup cooperatively loads a `TILE×TILE` sub-block of A and B into fast threadgroup shared memory before computing. Reduces global memory reads by a factor of `TILE`. |

**Default parameters** (configurable at the top of each source file):

```
n          = 2048   // matrix dimension (CPU benchmark)
blockSize  = 64     // CPU tile size (tuned to ~L1 cache)
numThreads = 8      // thread count for std::thread and OpenMP
TILE       = 16     // GPU threadgroup tile size (2 KB of shared memory per group)
```

---

## Project Structure

```
matrix-multiplication-cache-study/
├── final_matrix_mult.cpp     # CPU benchmark: all five implementations + timing harness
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
- **GPU benchmark:** macOS with Xcode installed; the Metal Toolchain component must be present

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
# CPU benchmark (n=2048, ~45 seconds on Apple M4)
./matrix_mult

# GPU benchmark (n=256 / 512 / 1024 / 2048, seconds total)
./metal_matrix_mult
```

Both binaries write CSV output (`results.csv` and `metal_results.csv`) for further analysis.

---

## Results

All measurements taken on **Apple M4** (macOS 26.5.1), 8 CPU threads, GPU tile size 16.

### CPU — `n = 2048`

| Method | Time (s) | Speedup vs Naive |
|--------|----------|-----------------|
| Naive (ijk) | 39.55 | 1.0× |
| Cache-Optimized (ikj) | 6.08 | 6.5× |
| Blocked (tile=64) | 5.92 | 6.7× |
| std::thread (8 threads) | 1.74 | 22.7× |
| OpenMP (8 threads) | 1.82 | 21.8× |

### GPU (Metal) — across matrix sizes

| Method | n=256 | n=512 | n=1024 | n=2048 | Speedup vs CPU Naive (n=2048) |
|--------|-------|-------|--------|--------|-------------------------------|
| GPU Naive | 0.82 ms | 4.49 ms | 12.0 ms | 56.8 ms | **~697×** |
| GPU Tiled | 1.31 ms | 3.56 ms | 5.65 ms | 34.0 ms | **~1,163×** |

### CPU speedup across matrix sizes

![Speedup vs Matrix Size](results/speedup_vs_matrix_size.png)

---

## Key Takeaways

**1. Loop order matters more at scale.**
Cache-Optimized (ikj) is nearly indistinguishable from Naive at small matrix sizes (as seen in the chart), but delivers a **6.5× speedup at n=2048**. The reason: at small n the entire matrix fits closer to cache; at large n, every column access in the naive loop becomes a guaranteed L2/L3 miss, and the difference compounds with n³ operations.

**2. Cache blocking adds modest further gain.**
Blocked tiling adds ~3% improvement over the already-reordered ikj loop. The ceiling is lower than theory predicts because `vector<vector<int>>` stores rows as separately heap-allocated arrays — the CPU must chase pointers between rows, which undermines the spatial locality benefit of tiling. A flat 1D array would show a larger gap.

**3. CPU parallelism is the biggest single lever on the CPU side.**
With 8 threads (std::thread or OpenMP), the parallel blocked kernel hits **~22.7×** over naive — far exceeding any single-threaded optimization. This dwarfs the cache-optimization gains in absolute terms.

**4. OpenMP and std::thread are nearly equivalent at large sizes.**
At n=256, OpenMP leads due to its thread pool (no per-call thread spawn cost). At n=2048 both are within 5% of each other — the parallel work dominates and the thread-management overhead is negligible.

**5. The GPU is in a different performance tier entirely.**
GPU Tiled at n=2048 finishes in **34 ms** vs **39.55 s** for CPU Naive — a **1,163× speedup**. Even compared against the best CPU result (std::thread at 1.74 s), the GPU is still **51× faster**. The M4's unified memory architecture means no CPU-to-GPU data transfer penalty; `MTLResourceStorageModeShared` buffers are accessed directly by both cores.

**6. GPU tiling crosses over around n=512.**
GPU Tiled is slower than GPU Naive at n=256 (threadgroup synchronization overhead dominates when the problem is tiny), but gains the upper hand at n=512 and delivers a **2.1× improvement** over GPU Naive at n=1024. This mirrors the CPU behavior — cache optimizations only pay off when the working set stops fitting in fast memory.

---

*Built during my Computer Architecture course to connect memory hierarchy theory with measurable performance.*
