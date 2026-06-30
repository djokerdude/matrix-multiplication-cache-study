# Cache-Aware Matrix Multiplication

A hands-on exploration of how **cache behavior** affects matrix multiplication performance. Built as a supplement to my Computer Architecture course to develop intuition for memory hierarchy, spatial/temporal locality, and parallel execution.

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

Matrix multiplication is an O(n³) operation — every element of the result requires a full dot product over a row and a column. The naive ijk loop order is simple, but it accesses matrix B column-by-column in memory (column-major traversal of a row-major array), causing **cache misses on nearly every inner-loop access** for large matrices.

This project benchmarks five implementations of the same computation to isolate the impact of:

- **Loop reordering** — change access patterns to be row-major
- **Cache blocking (tiling)** — partition matrices into sub-blocks that fit in L1/L2 cache
- **Parallelism** — spread work across CPU cores with `std::thread` and OpenMP

All methods are tested on square `n × n` matrices of `int` values and timed with `std::chrono::high_resolution_clock`.

---

## Algorithms

| Method | Key Idea |
|--------|----------|
| **Naive (ijk)** | Baseline triple nested loop. Inner loop walks column-major through B → frequent cache misses. |
| **Cache-Optimized (ikj)** | Reorders loops so the inner loop always strides row-major through B. Improves spatial locality. |
| **Blocked / Tiled** | Divides matrices into `blockSize × blockSize` tiles. Each tile fits in cache, enabling reuse before eviction (temporal locality). |
| **std::thread Blocked** | Assigns disjoint row-block ranges to `numThreads` OS threads, each running the blocked kernel independently. |
| **OpenMP Blocked** | Same blocking strategy, but parallelized with `#pragma omp parallel for` — lower thread-creation overhead than `std::thread`. |

Default parameters (configurable in `main`):

```
n          = 2048      // matrix dimension
blockSize  = 64        // tile size (tuned to L1 cache)
numThreads = 8         // thread count for std::thread and OpenMP
```

---

## Project Structure

```
matrix-multiplication-cache-study/
├── final_matrix_mult.cpp   # All five implementations + timing harness
├── Makefile                # Build rules (requires OpenMP)
├── results/
│   └── speedup_vs_matrix_size.png   # Speedup chart (see Results below)
└── .gitignore
```

---

## Build & Run

**Requirements:** a C++17 compiler with OpenMP support.

- **macOS (Homebrew GCC):**
  ```bash
  brew install gcc
  # Then edit Makefile: CXX = g++-14  (or whichever version was installed)
  ```
- **Linux (GCC):** OpenMP is included by default.

**Build and run:**
```bash
make
./matrix_mult
```

**Expected output (terminal):**
```
Method                 | Time (s)
----------------------------------
Naive                  | 42.3
Cache optimized        | 38.7
Blocked                | 39.1
std::thread (8) | 8.9
OpenMP (8)      | 8.5

Method                 | Time (s) | Speedup
-------------------------------------------
Naive                  | 42.3 | 1.0x
Cache optimized        | 38.7 | 1.09x
Blocked                | 39.1 | 1.08x
std::thread (8) | 8.9  | 4.75x
OpenMP (8)      | 8.5  | 4.98x
```

A `results.csv` file is also written with columns: `Method, Threads, Time, Speedup`.

**Clean up:**
```bash
make clean
```

---

## Results

The chart below shows speedup relative to the **Naive baseline** across three matrix sizes (n = 256, 512, 1024) with 8 threads.

![Speedup vs Matrix Size](results/speedup_vs_matrix_size.png)

### Observations

**Single-threaded optimizations (Cache-Optimized, Blocked) show minimal speedup (~1×)**

Both methods hover near 1× across all tested sizes. The likely culprit is the use of `vector<vector<int>>` for matrix storage — each row is a separately heap-allocated array, so even with an optimal access pattern the CPU must chase pointers rather than stride through contiguous memory. The theoretical cache benefit of tiling is undermined by this pointer-indirection overhead.

> **Lesson:** cache-friendly algorithms require cache-friendly data structures. A flat 1D array (`int*`) or `std::array` with manual index arithmetic would show a much larger gap here.

**Parallel methods scale well, converging around 5× with 8 threads**

`std::thread` and OpenMP both reach ~5× speedup at n = 512 and n = 1024, approaching the theoretical 8× maximum for 8 cores. The gap from 8× reflects thread-management overhead and memory-bandwidth contention across cores.

**OpenMP leads at small matrix sizes (n = 256)**

At n = 256, OpenMP achieves ~3.7× while `std::thread` achieves ~2.6×. This is because `std::thread` spawns and joins OS threads on every call — a fixed cost that is proportionally larger when the actual work is small. OpenMP's thread pool avoids this overhead.

**Speedup plateaus after n = 512**

Beyond n = 512, adding matrix size does not increase speedup because both methods are already utilizing all 8 cores fully. The bottleneck shifts from parallelism to memory bandwidth.

---

## Key Takeaways

1. **Loop order matters, but data layout matters more.** Reordering loops to achieve row-major access is a necessary but not sufficient condition for cache efficiency — the underlying container must also be contiguous in memory.

2. **Parallelism is the biggest lever here.** With 8 threads, both parallel approaches achieve ~5× speedup, far exceeding any single-threaded optimization.

3. **OpenMP is preferable for bursty or small workloads.** Its thread pool avoids per-call thread creation cost, making it more efficient than `std::thread` when matrix sizes are small.

4. **Tile size selection is non-trivial.** `blockSize = 64` was chosen to keep each tile (~16 KB for `int`) within typical L1 cache (32–64 KB), but optimal tuning is hardware-specific.

---

*Built during my Computer Architecture course to connect memory hierarchy theory with measurable performance.*
