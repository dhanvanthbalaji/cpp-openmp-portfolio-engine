# Parallel Cache-Blocked C++20 / OpenMP Engine for Markowitz Portfolio Analysis
*Covariance Construction, Tiled LU & Cholesky Solvers and LAPACK Benchmarks*

This is a high-performance C++20 Markowitz portfolio optimization engine, built as the numerical core of a larger financial engine. The engine starts by constructing a sample financial covariance matrix ($\Sigma$) across large asset universes from heavy-tailed Student-$t$ asset returns. It then solves $\Sigma \tilde{w} = \mathbf{1}$ for Global Minimum-Variance (GMV) portfolio weights using OpenMP tiled Cholesky and LU decomposition linear algebra solvers. Finally it is benchmarked against a few other algorithms including serial, non-tiled alternatives and the LAPACK LU and Cholesky linear algebraic solvers using pybind11 to connect Python and C++20.

### Headline Benchmark Summary (`Benchmakrig_graphs.py` Output)

| Solver Kernel | Stage 1 Median / IQR (GFLOP/s) | Stage 2 Median / IQR (GFLOP/s) | Stage 3 Median / IQR (Peak Thread Count, GFLOP/s) | Stage 4 Median / IQR (GFLOP/s) | Peak Throughput (GFLOP/s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Parallel Blocked Cholesky** | `10.23` / `1.08` | `16.88` / `2.30` | `17.00` / `2.84` | `17.59` / `6.35` | **`22.49`** ($M = 2487$) |
| **Parallel Blocked LU** | `9.59` / `1.15` | `9.82` / `1.62` | `11.65` / `0.30` | `12.01` / `0.36` | **`14.10`** ($M = 3317$) |
| **Parallel Unblocked LU** | `5.75` / `0.52` | `12.17` / `0.90` | `4.25` / `0.16` | — | **`12.79`** ($M = 1428$) |
| **Parallel Unblocked Cholesky** | `0.45` / `0.03` | `0.84` / `0.05` | `2.50` / `0.50` | — | **`2.94`** (`1` thread) |
| **Serial Cholesky** | `3.13` / `0.10` | `2.44` / `0.58` | `3.27` / `0.81` | — | **`4.50`** ($M = 295$) |
| **Serial LU** | `2.36` / `0.12` | `2.11` / `0.08` | `2.04` / `0.09` | — | **`3.92`** ($M = 517$) |
| **LAPACK Cholesky (`dpotrf`)** | — | — | — | `27.17` / `45.45` | **`72.34`** ($M = 4321$) |
| **LAPACK LU (`dgetrf`)** | — | — | — | `56.48` / `6.45` | **`80.04`** ($M = 3317$) |

> > *Environment: Python 3.12.11 (`MSVC v.1943 64 bit (AMD64)`), evaluated across up to `16` threads and matrix sizes up to `M = 4678`. Taken from `benchmark-v1`. Stage 2 and Stage 4 report each kernel's peak-performing bin; Stage 3 reports each kernel's peak thread count (`16` for Blocked Cholesky/LU, `12` for Unblocked LU, `1` for Unblocked Cholesky and Serial).*
> This is taken from `benchmark-v1`.

---

## Repository Structure

```text
├── engine.hpp                                  # Core covariance and solver function declarations
├── benchmarking.hpp                            # Benchmark struct and runner declarations
├── pipeline.hpp / pipeline.cpp                 # End-to-end GMV portfolio pipeline (covariance, Cholesky/LU, normalization)
├── ser_ALGO.cpp                                # Serial covariance, partial-pivoting LU & Cholesky baselines
├── par_ALGO.cpp                                # OpenMP covariance builder & unblocked/tiled LU and Cholesky kernels
├── Common_algebraic_formulas.cpp               # Matrix initialization, forward/backward substitution & normalization
├── Solvers.cpp                                 # End-to-end linear solve pipelines (factorization + substitution)
├── Benchmark.cpp                               # 4-stage benchmark harness, Student-t SPD generator & backward error
├── engine.cpp                                  # pybind11 module exposing the C++20 solvers & pipeline to Python (engine.pyd)
├── example.py                                  # Quick-start Python script generating random Student-t returns to compute GMV weights
├── engine/vcpkg.json                           # vcpkg manifest for OpenBLAS & pybind11 dependencies
├── engine_benchmarking_py.py                   # Runs the 13-iteration benchmark sweep with OpenMP core pinning
├── Benchmarking_cleaning_and_preproccesing.py  # Warm-up removal, residual validation & GFLOP/s preprocessing
├── Benchmakrig_graphs.py                       # Prints Stage 1–4 summary metrics & generates benchmark plots
├── clean_stage_1.csv ... clean_stage_4.csv     # Cleaned stage datasets (from benchmark_results_all.csv)
├── One_A_chart.png ... Four_B_chart.png        # Stage 1–4 performance & LAPACK comparison figures
├── ASSIGNMENT_1_VAR.slnx / .vcxproj            # Visual Studio C++20 / OpenMP solution files
└── README.md
```

---

## 1. How the Engine Works

### The Solvers (`ser_ALGO.cpp` & `par_ALGO.cpp`)
- **Covariance Matrix Builder:** The generated financial matrices are converted into a covariance matrix by subtracting their x-means and y-means. Both results are multiplied for each asset across all the assets involved and then those results are added and placed in the covariance matrix.
- **Serial Solvers:** The serial forms of the solvers LU and Cholesky Solvers were created in C++20 using no libraries or parallel suites in C++20
- **Parallel Unblocked Solvers:** We parallelize the LU and Cholesky decomposition serial forms by using OpenMP, which parallelizes code in a shared-memory system. In this untiled form, we apply `#pragma omp for` on the places in the code where there are no data dependencies.
- **Parallel Tiled (Cache-Blocked) Solvers:** For better cache locality, we used a blocking/tiling technique where we do this in row-major form (Note: which is the inverse of OpenBLAS LAPACK, where it is done column-wise), breaking a lot of data dependencies. Then we found the commonness as we spread that through the row to reduce computation significantly, and as we used this to break more data dependencies while making the answer correct, we were able to significantly improve the speed.

### How the Whole Pipeline Connects
- **Full Portfolio Solve (`Solvers.cpp`, `Common_algebraic_formulas.cpp` & `pipeline.cpp`):** The matrix is first sent into the Cholesky or LU solvers, then once solved, the resultant matrix is first sent to the forward substitution and then into the backward substitution. `pipeline.cpp` then normalizes the result into GMV weights (the benchmarks use the raw $b = \mathbf{1}$ solve, so the backward error is measured on the plain linear system).
- **C++ to Python Bridge (`engine.cpp` & `example.py`):** We saved the data required for analysis like thread no, matrix size, block_size, Type, residuals, and such related parameters into an initializer list, which is returned and then wrapped in a 2D vector (3D across runs in Python) for all subruns in a single run across all stages via pybind11, alongside `find_finan_preprocessed` for direct portfolio weight computation.

---

## 2. How the Benchmarking Works & Results

- **Fair Testing Rules (`Benchmark.cpp` & `engine_benchmarking_py.py`):** 
  - The benchmarking took around 2 hours 33 minutes to complete, which included running the C++ run 13 times in Python using pybind11 (with a 0.05s cooldown between runs).
  - The benchmarking was done without a fixed seed for `std::random` to show how well the engine performs in any combination of numbers which has no relation in picking those random numbers.
  - The first run was taken as a warm-up test run, then the other 12 runs was what was benchmarked. 
  - This was done on High Performance mode on a computer having an Intel Core i5. Note that the computer and charger, which was plugged in to preserve charge, were very hot by the end.
  - Then it was automatically saved as a CSV. Later in pandas, it was cleaned and preprocessed (it came without any `np.nan`, which is great)—dropping the first run as a warm-up and verifying backward error < `1e-12`—to find median and IQR (The IQR is shown as a band on the median line stretching from `(median + IQR/2.0)` to `(median - IQR/2.0)`, and also if required due to the deviations set across matrix size in Stages 2 and 4, it was binned and then the former were calculated).
  - Note that runs 9 and 10 are slower outliers because the thread count set at the end of Stage 4 carried over into the start of the next run, and we kept them in the dataset (It affects Stages 1 and 2).

### Stage 1 — Testing Different Tile (Block) Sizes
<p float="left">
  <img src="One_A_chart.png" width="49%" alt="Block Size Sweep Speedup" />
  <img src="One_B_chart.png" width="49%" alt="Algorithm Speedup Distribution" />
</p>

- Parallel Blocked LU hits its best speed around `block_size = 64` and then dips slightly, whereas Parallel Blocked Cholesky keeps getting faster as we increase the block size up to `256` (meanwhile Parallel Unblocked Cholesky ends up slower than serial).

### Stage 2 — Testing Bigger Matrix Sizes
<p float="left">
  <img src="Two_A_chart.png" width="49%" alt="LU Matrix Size Scaling" />
  <img src="Two_B_chart.png" width="49%" alt="Cholesky Matrix Size Scaling" />
</p>

- For smaller matrices, serial is faster because of threading overhead. Once the matrices get larger, Parallel Unblocked LU slows down past a certain size, whereas both Parallel Blocked LU and Parallel Blocked Cholesky hold onto their speedup all the way to the largest sizes.

### Stage 3 — Scaling from 1 to 16 CPU Threads
<p float="left">
  <img src="Three_A_chart.png" width="49%" alt="Cholesky Thread Scaling" />
  <img src="Three_B_chart.png" width="49%" alt="LU Thread Scaling" />
</p>

- Going from 1 to 16 threads, both Parallel Blocked solvers keep getting faster, while Parallel Unblocked LU stops scaling after a few threads and Parallel Unblocked Cholesky actually gets slower as threads increase.

### Stage 4 — Our Engine vs. LAPACK (Industry Standard)
<p float="left">
  <img src="Four_A_chart.png" width="49%" alt="LAPACK vs LU Engine" />
  <img src="Four_B_chart.png" width="49%" alt="LAPACK vs Cholesky Engine" />
</p>

- Against OpenBLAS LAPACK, Parallel Blocked LU gets around 20% of LAPACK's speed, while Parallel Blocked Cholesky gets around half of LAPACK's speed and even beats it on a few runs (LAPACK Cholesky's spread is very wide, with an IQR larger than its median, so this comparison is noisy).

---

## 3. How to Build & Run

1. **Compile `engine.pyd` (`Release | x64`):** Open `ASSIGNMENT_1_VAR.slnx` in Visual Studio (MSVC with `/std:c++20`, `/O2`, `/openmp`, and `pybind11`) and build the solution. Note that OpenBLAS needs to be installed at `C:\OpenBLAS`.
2. **Run the Portfolio Solver from Python (`example.py`):**
   ```bash
   python example.py
   ```
3. **Run Benchmarks & Clean Data (Optional — cleaned CSVs are already included):**
   ```bash
   python engine_benchmarking_py.py
   python Benchmarking_cleaning_and_preproccesing.py
   ```
4. **Regenerate Summary Metrics & All 8 Charts:**
   ```bash
   python Benchmakrig_graphs.py
   ```