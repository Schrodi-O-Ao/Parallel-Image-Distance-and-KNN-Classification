# Parallel Image Distance and KNN Classification

[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?style=flat-square&logo=cplusplus&logoColor=white)](https://isocpp.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](https://opensource.org/licenses/MIT)

A C++20 library implementing a dependency chain of five image-distance algorithms and using the final metric in a multithreaded brute-force K-Nearest Neighbors (KNN) classifier for the CIFAR-10 dataset. The project also provides companion synchronization and reduction utilities (`Barrier`, `ThreadPool`, `ParallelReduction`, `parallel_map`).

---

## Architecture

The distance algorithms build sequentially from single-pixel squared differences to full-image channel comparisons:

```mermaid
flowchart TD
    PIXEL["Algorithm 1: Pixel Squared Difference<br/>(x - y)^2"] --> ONE_D["Algorithm 2: 1D Parallel Euclidean Distance<br/>Chunked with atomic sum accumulator"]
    ONE_D --> TWO_D["Algorithm 3: 2D Parallel Euclidean Distance<br/>Row-parallel (calls Alg 2 per row) + nested variant"]
    TWO_D --> IMAGE["Algorithm 4: OpenCV Image Handling<br/>Load, convert RGB/grayscale, resize, batch compare"]
    TWO_D --> RMS_PERCENT["Algorithm 5: Percentage Distance<br/>Channel RMS / 255 * 100 (range 0 to 100%)"]
    IMAGE --> RMS_PERCENT
    RMS_PERCENT --> KNN["KNN Classifier<br/>Brute-force query against 50,000 CIFAR-10 images"]
    KNN --> TOPK["Select Nearest k<br/>std::nth_element + partial sort"]
    TOPK --> VOTE["Majority Vote Label<br/>+ assignment formula + vote_confidence"]
```

### Concurrency Strategy

1. **Outer loop parallel, inner loop sequential:** During KNN classification, worker threads pull candidate training image indices from a shared `std::atomic<size_t>` work index. To avoid CPU thread oversubscription, the inner distance comparison between two $32 \times 32 \times 3$ images runs sequentially on the pulling thread rather than spawning child threads.
2. **Companion utilities:** Reusable classes (`Barrier`, `ThreadPool`, `ParallelReduction`, `parallel_map`) are implemented in `include/parallel_utils.hpp` and demonstrated in `src/main.cpp`. They are standalone educational utilities and are intentionally decoupled from the core distance/KNN pipeline to eliminate thread-pool contention.

---

## Implemented Features

- **Algorithm 1 (`pixel_difference`):** Scalar squared difference $(x - y)^2$, integer variant, absolute difference, and normalized difference.
- **Algorithm 2 (`euclidean_distance_1d_parallel`):** Chunks 1D pixel arrays across `std::thread` workers, accumulating partial sums via `std::atomic<double>::fetch_add`.
- **Algorithm 3 (`euclidean_distance_2d_parallel`):** Row-parallel 2D distance delegating row computations to Algorithm 2. Also provides a nested variant (`euclidean_distance_2d_nested_parallel`) with independent row and pixel thread pools.
- **Algorithm 4 (`load_image`, `resize_image`, `batch_compare_images`):** OpenCV integration for image ingestion, BGR-to-RGB conversion, resizing, and atomic-index parallel batch comparisons.
- **Algorithm 5 (`percentage_distance_parallel`, `percentage_distance_detailed`):** Computes root-mean-square (RMS) error across all stored channel values, normalizes by the 8-bit dynamic range ($255.0$), and scales to $0$–$100\%$.
- **KNN Classifier (`KNNClassifier`):** Direct binary loader for CIFAR-10 batch files ($3{,}073$ bytes per record: 1-byte label + $3{,}072$ planar channel bytes interleaved into $32 \times 96$ rows). Brute-force evaluates queries against $50{,}000$ training images, finds the $k$ nearest via `std::nth_element`, and predicts labels by majority voting, reporting both the assignment confidence formula and a companion distance-weighted vote share (`vote_confidence` in `DistanceResult`).
- **Build & CI:** CMake copies `opencv_world*.dll` beside every built executable via a `POST_BUILD` rule on Windows so `ctest` and CLI binaries run cleanly without manual `PATH` edits. A GitHub Actions workflow (`.github/workflows/ci.yml`) configures, builds Release targets, and executes `ctest` on `windows-latest`.
- **Test Suite:** Six executables using a custom `TEST_ASSERT` macro that actively evaluates expressions in both Debug and Release builds (preventing silent bypass via `NDEBUG`).

---

## Benchmarks & Results

### 1D Distance Synthetic Benchmark (Algorithm 2)

Timing was evaluated on a synthetic array of **1,000,000 elements**, taking the best of 5 runs per thread count in an MSVC Release build.

#### Values in the current benchmark CSV

| Threads | Time (ms) | Speedup | Parallel Efficiency |
|---:|---:|---:|---:|
| 1 | 1.3633 | 1.00x | 100% |
| 2 | 0.7644 | 1.78x | 89% |
| 4 | 0.5481 | 2.49x | 62% |
| 8 | 0.6846 | 1.99x | 25% |
| 16 | 1.0897 | 1.25x | 8% |

*In this recorded run, 4 threads had the lowest time. The CSV does not record the CPU model or OS, so no hardware-specific conclusion is drawn. Raw data is stored in `benchmarks/results/benchmark_1d.csv` and visualized using `benchmarks/generate_plots.py`.*

> [!NOTE]
> - The **1 thread** baseline executes the parallel chunking implementation with `num_threads = 1`, not a separate single-threaded routine.
> - This benchmark measures **only** synthetic 1D array distance. It does **not** measure end-to-end KNN classification speed or overall application throughput.

---

### CIFAR-10 KNN Classification Results

Classification performance was measured using the full 10,000-image CIFAR-10 test set against all 50,000 training images ($500{,}000{,}000$ image comparisons) with $k = 5$ and 16 worker threads (raw log committed in `benchmarks/results/knn_cifar10_10k.txt`):

- **Test Images Evaluated:** All **10,000** test images (`3,398 / 10,000` correct).
- **Overall Top-1 Accuracy:** **33.98% +/- 0.47%** (random chance is 10.00%).
- **Total Runtime:** **393.0 seconds** (`392,981.73 ms`, **39.30 ms** per test image).

#### Per-Class Accuracy (n = 1,000 per class)

| Class | Correct | Accuracy |
|---|---:|---:|
| `ship` | 655 / 1,000 | 65.50% |
| `airplane` | 537 / 1,000 | 53.70% |
| `deer` | 514 / 1,000 | 51.40% |
| `bird` | 452 / 1,000 | 45.20% |
| `frog` | 248 / 1,000 | 24.80% |
| `dog` | 220 / 1,000 | 22.00% |
| `cat` | 217 / 1,000 | 21.70% |
| `horse` | 210 / 1,000 | 21.00% |
| `automobile` | 205 / 1,000 | 20.50% |
| `truck` | 140 / 1,000 | 14.00% |

#### Statistical Context & Claims Scope

1. **Accuracy Baseline:** Raw-pixel $L_2$ Euclidean distance without feature extraction on CIFAR-10 achieves roughly **33% to 35%** top-1 accuracy (matching standard academic baselines such as Cornell CS 5670 / Stanford CS 231n). Background color dominance favors uniform sky/water classes (`ship`, `airplane`) over textured vehicle classes (`truck`, `automobile`).
2. **Error Bounds:** On $n = 10{,}000$ test images, binomial standard error is $\sigma = \sqrt{\frac{0.3398 \times 0.6602}{10000}} \approx 0.47\%$. The CLI supports `--num-images N`, `--threads T`, and `--quiet` flags.

---

### The Assignment Confidence Score vs `vote_confidence`

The KNN implementation preserves the course assignment formula in `DistanceResult::confidence`:

$$\text{Confidence} = 1.0 - \frac{\min(d)}{k \cdot \sum_{i=1}^k d_i}$$

Where $\min(d)$ is the minimum percentage distance among the $k$ nearest neighbors and $\sum d$ is their sum.

> [!IMPORTANT]
> **Mathematical Limitation:**
> Because $\min(d) \le \text{mean}(d) = \frac{\sum d}{k}$, the subtracted term satisfies:
> $$\frac{\min(d)}{k \cdot \sum d} \le \frac{1}{k^2}$$
> For $k = 5$, $\frac{1}{k^2} = 0.04$. Consequently, **this formula is mathematically constrained to $\ge 96.0\%$ at all times** (clamped to $[96.0\%, 100.0\%]$), regardless of whether neighbor votes agree or split. Alongside that untouched assignment field, `DistanceResult::vote_confidence` computes the distance-weighted neighbor vote share ($\frac{\sum_{i: y_i = \hat{y}} (d_i + \epsilon)^{-1}}{\sum_{j=1}^k (d_j + \epsilon)^{-1}} \times 100$) across $[0, 100]$ so callers have an informative consensus measure.

---

### MPI & Hybrid Execution Status

- **Status:** **Disabled prototype.**
- Functions for MPI and hybrid MPI+threads exist inside `#ifdef USE_MPI` guards in `src/algorithm2.cpp` and `src/algorithm3.cpp`.
- However, `find_package(MPI)` and `-DUSE_MPI` are commented out in `CMakeLists.txt`. MPI code paths are **not** compiled, tested, or benchmarked in the default build.

---

## Quick Start

### Prerequisites

- C++20 compliant compiler (MSVC 2019+, GCC 10+, or Clang 11+).
- CMake 3.16 or newer.
- OpenCV 4.x (prebuilt Windows `x64/vc16` package via Chocolatey `choco install opencv -y` or official installer, with `-DOpenCV_DIR` pointing to the directory containing `OpenCVConfig.cmake`; CMake copies the OpenCV runtime DLL beside all built executables automatically via `POST_BUILD`).
- Python 3 with `matplotlib` (only required to regenerate benchmark plots).

### Build

```powershell
# Configure (point OpenCV_DIR to your OpenCV CMake directory)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DOpenCV_DIR="C:/opencv/build/x64/vc16/lib"

# Build all targets (also copies OpenCV runtime DLL next to executables)
cmake --build build --config Release
```

### Running the Demos

```powershell
# Run algorithm demos and 1D performance benchmark (generates benchmark_1d.csv)
.\build\Release\main.exe

# Run KNN classification on CIFAR-10 (default sample size: 150 images)
.\build\Release\knn_demo.exe data/cifar-10-batches-bin

# Run full 10,000-image CIFAR-10 evaluation with 16 threads
.\build\Release\knn_demo.exe data/cifar-10-batches-bin --num-images 10000 --threads 16 --quiet

# Regenerate benchmark visualization plots from CSV
python benchmarks/generate_plots.py
```

---

## Testing

Run all six CTest test suites. The tests use `TEST_ASSERT` from `tests/test_assert.hpp`, ensuring assertion checks remain active under both Debug and Release configurations:

```powershell
ctest --test-dir build -C Release --output-on-failure
```

Observed output after build:
```text
1/6 Test #1: test_algorithm1 ..................   Passed    0.04 sec
2/6 Test #2: test_algorithm2 ..................   Passed    0.04 sec
3/6 Test #3: test_algorithm3 ..................   Passed    0.04 sec
4/6 Test #4: test_algorithm4 ..................   Passed    0.04 sec
5/6 Test #5: test_algorithm5 ..................   Passed    0.03 sec
6/6 Test #6: test_knn .........................   Passed    1.95 sec

100% tests passed, 0 tests failed out of 6
```

---

## Project Structure

```text
.
├── .github/workflows/ci.yml    # Windows GitHub Actions CI (CMake + Release build + CTest)
├── CMakeLists.txt              # CMake build configuration (C++20, OpenCV, POST_BUILD DLL copy)
├── README.md                   # Project documentation
├── include/
│   ├── common.hpp              # Shared data types (Image, CIFARImage, DistanceResult)
│   ├── algorithm1.hpp          # Pixel difference functions (squared, abs, normalized)
│   ├── algorithm2.hpp          # 1D parallel Euclidean distance (chunked + atomic accumulator)
│   ├── algorithm3.hpp          # 2D parallel Euclidean distance (row-parallel & nested)
│   ├── algorithm4.hpp          # OpenCV image loading, conversion, resizing, batch comparison
│   ├── algorithm5.hpp          # RMS percentage distance & similarity mapping
│   ├── knn_classifier.hpp      # KNN classifier declaration for CIFAR-10
│   └── parallel_utils.hpp      # Barrier, ThreadPool, ParallelReduction, parallel_map
├── src/
│   ├── algorithm1.cpp          # Inline implementations header linkage
│   ├── algorithm2.cpp          # 1D distance implementation (+ optional MPI stubs)
│   ├── algorithm3.cpp          # 2D distance implementation (+ optional MPI stubs)
│   ├── algorithm4.cpp          # OpenCV image conversion and batch comparison
│   ├── algorithm5.cpp          # RMS percentage distance implementation
│   ├── common.cpp              # Common linkage
│   ├── knn_classifier.cpp      # CIFAR-10 binary reader, parallel KNN, voting & vote_confidence
│   ├── knn_demo.cpp            # CIFAR-10 classification CLI demo (--num-images, --threads, --quiet)
│   ├── main.cpp                # Algorithm demonstrations and 1D performance benchmark
│   └── parallel_utils.cpp      # Thread count estimation utility
├── tests/
│   ├── test_assert.hpp         # Non-NDEBUG test assertion macro
│   ├── test_algorithm1.cpp     # Test suite for Algorithm 1
│   ├── test_algorithm2.cpp     # Test suite for Algorithm 2
│   ├── test_algorithm3.cpp     # Test suite for Algorithm 3
│   ├── test_algorithm4.cpp     # Test suite for Algorithm 4
│   ├── test_algorithm5.cpp     # Test suite for Algorithm 5
│   └── test_knn.cpp            # Test suite for KNN, CIFAR-10 loading, & vote_confidence
├── benchmarks/
│   ├── generate_plots.py       # Python script generating speedup & efficiency curves
│   ├── README.md               # Benchmark execution guide
│   └── results/
│       ├── benchmark_1d.csv    # Benchmark timing output (1M elements)
│       ├── knn_cifar10_10k.txt # Full 10,000-image CIFAR-10 classification output
│       ├── speedup_curve.png   # Measured vs Amdahl speedup plot
│       ├── execution_time.png  # Execution time bar chart
│       └── efficiency.png      # Parallel efficiency bar chart
└── data/
    └── cifar-10-batches-bin/   # CIFAR-10 binary dataset (5 training batches + 1 test batch)
```

---

## License

MIT License

Copyright (c) 2026 Schrodi-Ø-Ao
