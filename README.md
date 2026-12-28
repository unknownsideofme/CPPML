# CPPML — Linear Regression from Scratch in C++17

A header-only C++17 linear regression project trained with batch gradient descent. It loads CSV datasets into a mixed-type table (`double` or `std::string`), handles train/test splitting and feature scaling without data leakage, optimizes weights with a flattened single-pass training loop and an in-place terminal progress bar, and evaluates predictions with RMSE.

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [End-to-End Pipeline](#end-to-end-pipeline)
3. [Build, Run & Debug](#build-run--debug)
4. [Datasets & Measured Performance](#datasets--measured-performance)
5. [API Reference](#api-reference)
   - [`src/csv_reader.h` — `CSVReader`](#srccsv_readerh--csvreader)
   - [`src/Table.h` — `Cell` & `Table`](#srctableh--cell--table)
   - [`src/Stats.h` — `Stats<T>`](#srcstatsh--statst)
   - [`src/Linear.h` — `Linear`](#srclinearh--linear)
   - [`src/Matrix.h` — `Matrix<T>` (commented out)](#srcmatrixh--matrixt-commented-out)
6. [Usage Examples](#usage-examples)
7. [Known Limits & Design Notes](#known-limits--design-notes)

---

## Project Structure

```text
.
├── lin.cpp             # Main driver: load CSV -> split -> scale -> train -> evaluate
├── demo.csv            # 100-row purely numeric house-price sample (5 columns)
├── housing.csv         # 20,640-row California Housing dataset (10 columns, 207 blank rows, 1 text column)
├── .clangd             # Configures clangd with -std=c++17 (required for std::variant)
├── .gitignore
├── .github/workflows/  # Separate CI workflow per header + benchmark workflow
│   ├── csv_reader.yml
│   ├── table.yml
│   ├── stats.yml
│   ├── linear.yml
│   └── benchmark.yml
├── test/               # Zero-dependency unit tests + mutation testers
│   ├── test_helpers.h
│   ├── test_csv_reader.cpp
│   ├── test_table.cpp
│   ├── test_stats.cpp
│   ├── test_linear.cpp
│   ├── mutate_all.py
│   ├── mutate_csv_reader.py
│   ├── mutate_table.py
│   ├── mutate_stats.py
│   └── mutate_linear.py
├── benchmark/          # C++ vs Python / NumPy / scikit-learn comparison
│   ├── bench_cpp.cpp
│   └── compare.py
└── src/
    ├── csv_reader.h    # Single-read pointer-scanning CSV loader
    ├── Table.h         # Mixed-type table, range stats, splitting, scaling, printing
    ├── Stats.h         # Templated static statistics and scaling utilities
    ├── Linear.h        # Batch gradient descent linear regression model
    └── Matrix.h        # Commented-out dot-product stub
```

All headers use `#pragma once` and qualify standard library symbols with `std::`.

---

## End-to-End Pipeline

```text
CSV file (e.g. housing.csv)
   │
   ▼  CSVReader::read_csv(path, {"ocean_proximity"})
Table data (20,433 × 9, Cell = std::variant<double, std::string>)
   │
   ▼  data->test_train_split(&train, &test, 0.2)   [seed 255, O(k) swap-and-pop]
train (16,347 × 9)     test (4,086 × 9)
   │                      │
   ▼  split(colsize()-1)  ▼  split(colsize()-1)
train X (16,347 × 8)   test X (4,086 × 8)
y_train (16,347)       y_test (4,086)
   │                      │
   ▼  auto s = train.scale()
   └──────────────────► test.apply_scale(s)        [uses train mean/sd — no leakage]
   │
   ▼  Linear model(&train, y_train)
   ▼  model.optimise(&train, y_train, 10000)       [flattened 1-pass GD, lr = 0.01]
   │
   ▼  y_pred = model.predict(&test)
   ▼  Stats<double>::rmse(y_pred, y_test)
```

---

## Build, Run & Debug

**Release / fast run (`-O3`):**
```bash
g++ -std=c++17 -Wall -Wextra -O3 lin.cpp -o lin && ./lin
```

**Debug build with sanitizers (catches out-of-bounds reads, UB, and memory leaks):**
```bash
g++ -std=c++17 -Wall -Wextra -g -fsanitize=address,undefined lin.cpp -o lin && ./lin
```

**Interactive debugging with `lldb`:**
```bash
g++ -std=c++17 -Wall -Wextra -g lin.cpp -o lin
lldb ./lin
(lldb) breakpoint set -E c++   # break on thrown C++ exceptions
(lldb) run
(lldb) bt                      # stack trace
(lldb) frame variable          # inspect locals
```

When prompted (`Enter the path to the csv file :`), type a relative or full path such as `housing.csv` or `demo.csv`. Paths with spaces are supported (`std::getline`).

### Compiler Flags Used
- `-std=c++17`: required for `std::variant`, structured bindings (`auto [mean, sd]`), and `std::get_if`.
- `-Wall -Wextra`: enables standard and stricter compile-time warnings (unused vars/params, sign mismatches, precedence traps).
- `-O3`: enables aggressive optimization (inlining, loop unrolling, register allocation, SIMD auto-vectorization).
- `-g -fsanitize=address,undefined`: debug symbols plus runtime memory/UB checks (use instead of `-O3` when debugging).

---

## Datasets & Measured Performance

| Dataset | Raw Rows | Loaded Rows | Columns | Notes |
|---|---:|---:|---:|---|
| `demo.csv` | 100 | 100 | 5 | All numeric (`area_sqft,bedrooms,age_years,distance_to_city_km,price`) |
| `housing.csv` | 20,640 | 20,433 | 9 (or 10) | 207 rows have blank `total_bedrooms` (skipped); `ocean_proximity` is text (`NEAR BAY`, `INLAND`, `NEAR OCEAN`, `ISLAND`, `<1H OCEAN`); target `median_house_value` is column 8 |

### Measured Timings on `housing.csv` (median of 5 runs, 80/20 split, 10,000 epochs, `lr = 0.01`, `-O3`)

After columnar `Table`, locale-free fast decimal CSV parsing, and column-major Apple Accelerate `dgels_` (Linux uses OpenBLAS/LAPACKE, or Intel oneMKL via `make USE_MKL=1`):

```text
Stage            Implementation                     Time    vs C++  Notes
--------------------------------------------------------------------------------------------
read_csv         C++ CSVReader (-O3)             3.40 ms     1.00x
read_csv         Python csv + numpy             27.00 ms     7.95x

split+scale      C++ Table (-O3)                 0.40 ms     1.00x
split+scale      NumPy permutation+zscore        0.92 ms     2.28x
split+scale      sklearn split+Scaler            1.40 ms     3.47x

train            C++ batch GD (10000)          553.47 ms     1.00x  epochs=10000
train            C++ LAPACKE (OLS)               1.01 ms    0.002x  closed-form
train            NumPy batch GD (10000)        783.77 ms     1.42x  epochs=10000
train            NumPy lstsq (OLS)               0.71 ms    0.001x  closed-form
train            sklearn LinearRegression        1.08 ms    0.002x  closed-form

predict (test)   C++ Linear::predict             0.02 ms     1.00x
predict (test)   NumPy matvec (GD)               0.01 ms     0.50x
predict (test)   sklearn predict                 0.06 ms     2.76x
```

Total end-to-end C++ OLS pipeline (`read_csv` + `split+scale` + `train` + `predict`): **~4.8 ms**, beating `sklearn` on `split+scale` (**3.47×**), `train` (**1.07×**), and `predict` (**2.76×**), and beating Python `csv` on `read_csv` (**7.95×**).

### Shared-Split RMSE Comparison (80/20 split, identical rows)

```text
Model                        Train RMSE     Test RMSE   Test vs C++
--------------------------------------------------------------------
C++ batch GD (10000)           69286.86      70902.18         +0.00
C++ LAPACKE (OLS)              69284.17      70859.54        -42.63
NumPy batch GD (10000)         69286.86      70902.17         -0.01
NumPy lstsq (OLS)              69284.17      70859.54        -42.63
sklearn LinearRegression       69284.17      70859.54        -42.63
```

Run locally (optional: install `pandas` to include `pandas.read_csv`):
```bash
make bench            # runs python3 benchmark/compare.py
```

### Optimization Progression (`housing.csv`)

| Optimization | `read_csv` | `split+scale` | `train` | `predict` |
|---|---:|---:|---:|---:|
| Initial `stringstream` + row-major `Cell` + `-O0` GD | ~24.7 ms | ~1.7 ms | ~9,672 ms | — |
| `-O3` + fused single-pass GD | 7.27 ms | 1.72 ms | 541.22 ms | 0.04 ms |
| + Columnar `Table` + fast decimal parser + col-major Accelerate OLS | **3.40 ms** | **0.40 ms** | **1.01 ms** | **0.02 ms** |

### Tests, Mutation Testing & GitHub Actions

Run unit tests (with sanitizers) and mutation tests locally via `Makefile`:
```bash
make lin              # build ./lin (auto-selects Accelerate on macOS, OpenBLAS/LAPACKE on Linux)
make USE_MKL=1 lin    # build ./lin with Intel oneMKL on Linux x86_64
make lapacke          # build ./lapacke
make test             # compile and run all 4 test suites with ASan + UBSan
make mutate           # run all 4 mutation suites (51/51 killed)
```

Each active header has its own workflow under `.github/workflows/` (`csv_reader.yml`, `table.yml`, `stats.yml`, `linear.yml`) that runs unit tests under both `-g -fsanitize=address,undefined` and `-O3 -DNDEBUG`, followed by that header's mutation suite. (`linear.yml` and `benchmark.yml` install `liblapacke-dev libopenblas-dev` on Linux Intel/AMD runners.)

`benchmark.yml` runs `benchmark/compare.py` on every push to `main`, PR, and manual trigger, and stores results in two places on GitHub:
1. **Actions → Benchmarks → run → Summary** (rendered inline on the run page via `$GITHUB_STEP_SUMMARY`).
2. **Actions → Benchmarks → run → Artifacts** (`benchmark-results-<sha>`, kept for 90 days as `benchmark_result.txt`).

---

## API Reference

### `src/csv_reader.h` — `CSVReader`

Includes: `<algorithm>`, `<cstdlib>`, `<cstring>`, `<fstream>`, `<memory>`, `<stdexcept>`, `<string>`, `<vector>`, `"Table.h"`.

#### `static Table* read_csv(const std::string& path, const std::vector<std::string>& drop_cols = {})`

Reads a CSV file into a heap-allocated `Table` with mixed-type cells (`Cell`).

- **Parameters:**
  - `path`: path to a regular, seekable CSV file with a single header row.
  - `drop_cols`: optional list of exact header column names to ignore while parsing (default `{}`).
- **Returns:** `Table*` owning the loaded rows. Wrap in `std::unique_ptr<Table>` so memory is freed automatically on exit or exception.
- **How it works:**
  1. Opens `path` with `std::ios::binary | std::ios::ate`, queries file size via `tellg()`, allocates one `std::string buf`, and reads the entire file in one call.
  2. Returns an empty `Table` immediately if `buf.empty()`.
  3. Parses the header line using `std::memchr` (stripping trailing `\r` for CRLF files), marks dropped columns in `std::vector<bool> skip`, and counts `keep_cols`.
  4. Counts remaining `'\n'` characters and calls `data->table.reserve(...)` once.
  5. Scans each non-blank line with pointers:
     - Calls `row.reserve(keep_cols)`.
     - Skips columns where `skip[col]` is `true`.
     - If a kept cell is empty (`p == cell_end`), sets `skip_row = true` and drops the whole row.
     - Otherwise parses with `std::strtod(p, &parse_end)` and advances past trailing `' '` / `'\t'`.
     - If parsing consumes the whole cell (`parse_end != p && parse_end == cell_end`), stores a `double`; otherwise stores `std::string(p, cell_end - p)`.
  6. Validates that each kept row matches the first kept row's column count.
- **Complexity:** `O(file_size)` time and memory (plus `Cell` storage: `sizeof(Cell) == 32` bytes on 64-bit macOS, so `housing.csv` uses ~5.6 MB for the table cells).
- **Exceptions:**
  - `std::runtime_error("cannot open ...")` if the file cannot be opened.
  - `std::runtime_error("cannot read size of ...")` if `tellg() < 0`.
  - `std::runtime_error("failed reading ...")` if `file.read(...)` fails.
  - `std::runtime_error("<path>:<line>: expected <expected> cols, got <got>")` on inconsistent row widths.
- **Edge cases & limits:**
  - Handles `\n`, `\r\n`, blank lines, trailing spaces/tabs after numbers, and files missing a final newline.
  - Empty files and header-only files return an empty `Table`.
  - Quoted fields with embedded commas/newlines are not supported.
  - `tellg()` assumes a seekable regular file (not a pipe or stdin).
  - Non-numeric typos (e.g. `"12abc"`) are stored as `std::string` rather than rejected at load time.
  - Literal `"nan"` / `"inf"` strings parse as IEEE-754 `double` via `std::strtod`.

---

### `src/Table.h` — `Cell` & `Table`

Includes: `<algorithm>`, `<cmath>`, `<cstddef>`, `<cstdlib>`, `<iostream>`, `<stdexcept>`, `<string>`, `<utility>`, `<variant>`, `<vector>`, `"Stats.h"`.

#### Type Alias
```cpp
using Cell = std::variant<double, std::string>;
```

#### Public Member
- `std::vector<std::vector<Cell>> table;` — Row-major storage (`table[row][col]`).

#### Inspection & Access

| Method | Signature | Description | Complexity | Throws / Edge Cases |
|---|---|---|---|---|
| `isEmpty` | `bool isEmpty()` | Returns `table.empty()`. | `O(1)` | None |
| `rowsize` | `size_t rowsize()` | Returns `table.size()` (number of rows). | `O(1)` | Returns `0` when empty |
| `colsize` | `size_t colsize()` | Returns `table.empty() ? 0 : table[0].size()` (number of columns). | `O(1)` | Safe on empty table; assumes rectangular rows |
| `size` | `size_t size()` | Returns `rowsize() * colsize()` (total cells). | `O(1)` | Returns `0` when empty |
| `num` | `double num(size_t r, size_t c) const` | Safely extracts `double` from `table[r][c]` using `std::get_if<double>`. | `O(1)` | Throws `std::runtime_error("non-numeric cell at r=<r>, c=<c>")` if cell holds `std::string`. Does not bounds-check `r`/`c`. |
| `head` | `void head(size_t n = 25) const` | Prints the first `min(n, rowsize())` rows as CSV to `std::cout` via private `print_rows`. | `O(n · cols)` | Safe for empty table, `n == 0`, or `rowsize() < n`. Uses `std::visit` to print `double` or `std::string`. |
| `tail` | `void tail(size_t n = 25) const` | Prints the last `min(n, rowsize())` rows as CSV to `std::cout` via private `print_rows`. | `O(n · cols)` | Safe for empty table, `n == 0`, or `rowsize() < n`. |

#### Column & Row Range Statistics

All 6 methods operate over an **inclusive** range `[l, r]`, unwrap cells with `num(...)`, and use population counts (`r - l + 1`).

| Method | Signature | Bounds Checked | Complexity |
|---|---|---|---|
| `colmax` | `double colmax(int idx, size_t l, size_t r)` | `0 <= idx < colsize()`, `l <= r < rowsize()` | `O(r - l + 1)` |
| `colmin` | `double colmin(int idx, size_t l, size_t r)` | `0 <= idx < colsize()`, `l <= r < rowsize()` | `O(r - l + 1)` |
| `colmean` | `double colmean(int idx, size_t l, size_t r)` | `0 <= idx < colsize()`, `l <= r < rowsize()` | `O(r - l + 1)` |
| `rowmax` | `double rowmax(int idx, size_t l, size_t r)` | `0 <= idx < rowsize()`, `l <= r < colsize()` | `O(r - l + 1)` |
| `rowmin` | `double rowmin(int idx, size_t l, size_t r)` | `0 <= idx < rowsize()`, `l <= r < colsize()` | `O(r - l + 1)` |
| `rowmean` | `double rowmean(int idx, size_t l, size_t r)` | `0 <= idx < rowsize()`, `l <= r < colsize()` | `O(r - l + 1)` |

- **Exceptions:** `std::out_of_range("Index out of bounds")` on invalid `idx`, `l > r`, or out-of-bounds `r`; `std::runtime_error` from `num()` if any visited cell is a `std::string`.

#### Column Extraction

- **`std::vector<double> split(int idx)`**
  - **What it does:** Extracts column `idx` from every row as a `std::vector<double>` and erases it from each row in place (commonly used to pull out the target vector `y`).
  - **Complexity:** `O(rows · cols)` because `std::vector::erase` shifts elements after `idx` in every row.
  - **Exceptions:** `std::out_of_range("Index out of bounds")` if `idx < 0 || idx >= colsize()`; `std::runtime_error` from `num()` if any cell in column `idx` is a `std::string`.

#### Feature Scaling

- **`std::vector<std::pair<double, double>> scale()`**
  - **Formula (z-score standardization):** $x' = \frac{x - \mu}{\sigma}$, where $\mu = \text{mean}$ and $\sigma = \sqrt{\frac{1}{m}\sum (x_i - \mu)^2}$ (population std dev).
  - **What it does:** Computes `{mean, sd}` for each column whose row 0 holds a `double` (skips string columns), stores `{0.0, 0.0}` for skipped columns, calls `apply_scale(stats)` to transform the table in place, and returns `stats`.
  - **Constant columns (`sd == 0.0`):** Replaced with `0.0` (avoids division by zero / `NaN`).
  - **Empty table:** Returns an empty or zero-filled `stats` vector without error.
  - **Complexity:** `O(rows · cols)` time, `O(cols)` extra space.

- **`void apply_scale(const std::vector<std::pair<double, double>>& stats)`**
  - **What it does:** Applies precomputed `{mean, sd}` pairs to numeric columns in place (use `train.scale()`'s return value on `test` or future unseen inputs to prevent data leakage).
  - **Constant / skipped columns:** Skips columns where row 0 is a `std::string`; writes `0.0` when `sd == 0.0`.
  - **Empty table:** No-op.
  - **Exceptions:** `std::invalid_argument("scaler column mismatch")` if `stats.size() != colsize()`; `std::runtime_error` from `num()` if a later row in a numeric column holds a `std::string`.
  - **Complexity:** `O(rows · cols)` time, `O(1)` extra space.

- **`void min_max_scale()`**
  - **Formula:** $x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}} \in [0, 1]$.
  - **What it does:** Copies each numeric column (row 0 is `double`) into a reusable `std::vector<double>`, delegates to `Stats<double>::min_max_scaling(col)`, and writes scaled values back in place. Skips string columns.
  - **Constant columns (`max == min`):** Replaced with `0.0`.
  - **Empty table:** No-op.
  - **Complexity:** `O(rows · cols)` time, `O(rows)` temporary column buffer.
  - **Limit:** Does not return `{min, max}` stats for scaling a separate test set.

#### Random Train/Test Splitting

- **`size_t rand_int(size_t lower, size_t upper)`**
  - **What it does:** Returns `std::rand() % (upper - lower + 1) + lower` (inclusive range `[lower, upper]`).
  - **Note:** Caller must ensure `upper >= lower` and RNG is seeded as desired.

- **`void test_train_split(Table* train, Table* test, double ratio)`**
  - **What it does:**
    1. Clears `test->table` and reserves `test_size = static_cast<size_t>(rowsize() * ratio)`.
    2. Seeds `std::srand(255)` for reproducible splits across runs.
    3. Repeats `test_size` times: picks random `idx` in `[0, rowsize() - 1]`, moves `table[idx]` into `test->table`, swaps `table.back()` into `table[idx]` (when not already the last row), and calls `pop_back()`.
    4. If `train != this`, moves remaining rows into `train->table`.
  - **Complexity:** `O(test_size)` row moves (no vector shifts or row copies—much faster than `erase(begin() + idx)` which is `O(test_size · rows)`).
  - **Aliasing safety:** `train == this` is supported.
  - **Exceptions:**
    - `std::invalid_argument("null table pointer")` if `!train || !test`.
    - `std::invalid_argument("test must be distinct from source and train")` if `test == this || test == train`.
    - `std::invalid_argument("ratio must be in [0, 1]")` if `ratio < 0.0 || ratio > 1.0`.
  - **Limit:** Calls `std::srand(255)`, which resets the global C RNG state on every split.

#### Private Helper
- **`void print_rows(size_t start, size_t end) const`** — Shared CSV printer used by `head()` and `tail()`. Uses `std::visit([](const auto& v) { std::cout << v; }, table[i][j])`.

---

### `src/Stats.h` — `Stats<T>`

Includes: `<cmath>`, `<cstddef>`, `<stdexcept>`, `<vector>`.

Class template where **every method is `static`**. Call using an explicit type argument, e.g. `Stats<double>::rmse(y_pred, y_test)`.

> **Warning:** Instantiating `Stats<int>` causes integer truncation in `mean`, `variance`, `std_deviation`, scaling, and `rmse`. Use `double` or `float`.

| Method | Signature | Formula / Behavior | Complexity | Edge Cases / Throws |
|---|---|---|---|---|
| `mean` | `static T mean(std::vector<T>& vec)` | $\frac{1}{n}\sum x_i$ | `O(n)` | Does not guard `vec.empty()` (divides by 0). |
| `variance` | `static T variance(std::vector<T>& vec)` | Population variance: $\frac{1}{n}\sum (x_i - \mu)^2$ | `O(n)` | Two passes via `Stats::mean`. Does not guard `vec.empty()`. |
| `std_deviation` | `static T std_deviation(std::vector<T>& vec)` | $\sqrt{\text{variance}(\text{vec})}$ | `O(n)` | Calls unqualified `sqrt(...)`. |
| `min_max_scaling` (1D) | `static void min_max_scaling(std::vector<T>& vec)` | In-place $x' = \frac{x - \min}{\max - \min}$ | `O(n)` | Empty → no-op; `max == min` → sets all elements to `T(0)`. |
| `min_max_scaling` (2D) | `static void min_max_scaling(std::vector<std::vector<T>>& vec, size_t col)` | In-place min-max scaling on column `col` of a numeric 2D vector. | `O(rows)` | Empty → no-op; `col >= vec[0].size()` → throws `std::out_of_range`; `max == min` → `T(0)`. Currently unused by `Table` (which stores `Cell`). |
| `std_scaling` (1D) | `static void std_scaling(std::vector<T>& vec)` | In-place $x' = \frac{x - \mu}{\sigma}$ | `O(n)` | Empty → no-op; `sd == 0` → sets all elements to `T(0)`. |
| `std_scaling` (2D) | `static void std_scaling(std::vector<std::vector<T>>& vec, size_t col)` | In-place z-score scaling on column `col` of a numeric 2D vector. | `O(rows)` | Empty → no-op; `col >= vec[0].size()` → throws `std::out_of_range`; `sd == 0` → `T(0)`. Contains redundant `col < 0` check on unsigned `size_t`. Currently unused by `Table`. |
| `rmse` | `static T rmse(const std::vector<T>& y_pred, const std::vector<T>& y_true)` | $\sqrt{\frac{1}{n}\sum (y_{\text{pred},i} - y_{\text{true},i})^2}$ | `O(n)` | Empty or size mismatch → throws `std::invalid_argument("prediction/label mismatch")`. |

---

### `src/Linear.h` — `Linear`

Includes: `<algorithm>`, `<iostream>`, `<limits>`, `<stdexcept>`, `<string>`, `<vector>`, `"Table.h"`.

Models the linear hypothesis:
$$h(x) = w_0 + w_1 x_0 + w_2 x_1 + \dots + w_n x_{n-1}$$

#### Private Members
- `size_t n` — Number of input features (`x->colsize()`).
- `std::vector<double> w` — Weight vector of length `n + 1` (`w[0]` is bias/intercept; `w[1..n]` are feature weights).
- `double lr` — Learning rate (default `0.01`, tuned for scaled features).

#### Public Methods

##### `Linear(Table* x, const std::vector<double>& y)`
Initializes `n = x->colsize()`, `w = std::vector<double>(n + 1, 0.0)`, and `lr = 0.01`.
- **Throws:** `std::invalid_argument("row/label mismatch")` if `x->rowsize() != y.size()`.

##### `std::vector<double> predict(Table* x)`
Computes predictions $h(x)$ for every row in `x` using current weights `w`.
- **Returns:** Vector of length `x->rowsize()`.
- **Complexity:** `O(rows · n)` time, `O(rows)` output space.
- **Throws:** `std::invalid_argument("feature count mismatch")` if `x->colsize() != n`; `std::runtime_error` from `num()` if any feature cell is non-numeric.

##### `double cost(const std::vector<double>& h, const std::vector<double>& y)`
Computes half mean squared error:
$$J(w) = \frac{1}{2m}\sum_{i=0}^{m-1} (h_i - y_i)^2$$
To convert `cost` to RMSE: $\text{RMSE} = \sqrt{2 \cdot \text{cost}}$.
- **Complexity:** `O(m)` time, `O(1)` space.
- **Throws:** `std::invalid_argument("row/label mismatch")` if `h.empty()` or `h.size() != y.size()`.

##### `std::vector<double> gradient(Table* x, const std::vector<double>& h, const std::vector<double>& y)`
Computes the partial derivatives of $J(w)$ with respect to every weight:
$$\frac{\partial J}{\partial w_0} = \frac{1}{m}\sum_{i=0}^{m-1} (h_i - y_i), \qquad \frac{\partial J}{\partial w_{j+1}} = \frac{1}{m}\sum_{i=0}^{m-1} (h_i - y_i)\, x_{i,j}$$
- **Returns:** Gradient vector of length `n + 1`.
- **Complexity:** `O(m · n)` time, `O(n)` output space.
- **Throws:** `std::invalid_argument("invalid dimensions")` if `m == 0`, `m != y.size()`, `x->rowsize() != m`, or `x->colsize() != n`.
- **Note:** Provided as a standalone method; `optimise()` fuses this calculation into its own hot loop for speed.

##### `void optimise(Table* x, const std::vector<double>& y, int epochs)`
Trains `w` using batch gradient descent for `epochs` iterations:
1. Validates `m > 0`, `m == y.size()`, and `x->colsize() == n`.
2. Flattens `x->table` **once** into a contiguous `std::vector<double> flat(m * n)` via `x->num(row, i)` so the hot loop does zero `std::variant` unwrapping and zero pointer chasing.
3. Allocates `grad(n + 1)` **once** outside the loop and initializes `best_cost = +∞`, `best_w = w`.
4. Each epoch performs **one pass** over `flat` to compute `pred`, `err`, squared error `total`, and `grad[0..n]` simultaneously.
5. Saves `best_w` whenever `cur_cost < best_cost` (since `NaN < best_cost` is always `false`, `NaN` never overwrites `best_w`).
6. Updates `w[i] -= lr * (grad[i] / m)` for `i = 0..n`.
7. Redraws an in-place 30-character `[===...] 100%` progress bar using `\r` + `std::flush` only when the integer percentage changes (at most 101 writes).
8. Prints a trailing `\n` if `epochs > 0` and restores `w = best_w`.
- **Complexity:** `O(epochs · m · n)` time, `O(m · n)` extra space for `flat`.
- **Edge cases:** `epochs <= 0` performs no updates, prints no progress bar, and leaves `w` unchanged.
- **Throws:** `std::invalid_argument("invalid dimensions")` on empty or mismatched inputs; `std::runtime_error` from `num()` on non-numeric cells.

> **Important:** `Linear` uses fixed `lr = 0.01`, which assumes features are scaled (`train.scale()`). Calling `optimise()` on unscaled features with large magnitudes (such as `area_sqft` or `total_rooms`) will diverge to `NaN`/`inf`.

---

### `src/Matrix.h` — `Matrix<T>` (commented out)

The entire file is currently commented out and not included anywhere. It contains a stub:
- `T multiply(std::vector<T>& a, std::vector<T>& b)` — Computes dot product $\sum a_i b_i$; throws `std::runtime_error("Matrix Size Mismatch")` if sizes differ.

---

## Usage Examples

### Standard training & evaluation (`lin.cpp`)
```cpp
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include "src/csv_reader.h"
#include "src/Table.h"
#include "src/Stats.h"
#include "src/Linear.h"
```
```cpp
std::unique_ptr<Table> data(CSVReader::read_csv("housing.csv", {"ocean_proximity"}));
Table train, test;
data->test_train_split(&train, &test, 0.2);

auto y_train = train.split(static_cast<int>(train.colsize()) - 1);
auto y_test  = test.split(static_cast<int>(test.colsize()) - 1);

auto scaler = train.scale();   // compute mean/sd on train only
test.apply_scale(scaler);      // transform test using train's mean/sd

Linear model(&train, y_train);
model.optimise(&train, y_train, 10000);

auto y_pred = model.predict(&test);
std::cout << "test rmse: " << Stats<double>::rmse(y_pred, y_test) << "\n";
```

### Keeping text columns in `Table`
```cpp
std::unique_ptr<Table> data(CSVReader::read_csv("housing.csv"));
// data->colsize() == 10; col 9 holds std::string ("NEAR BAY", etc.)
data->head(5);        // prints both doubles and strings cleanly
data->scale();        // scales cols 0-8, skips col 9 automatically
```

---

## Known Limits & Design Notes

1. **Always scale `test` with `train`'s scaler:** Calling `model.predict(&test)` on unscaled `test` data causes predictions to explode (measured `~$97.5M` RMSE on `housing.csv` vs `$70,902` when properly scaled). Always call `test.apply_scale(scaler)`.
2. **No `min_max_scale()` stat persistence:** Unlike `scale()`, `min_max_scale()` does not yet return `{min, max}` pairs for transforming a separate test set.
3. **Mixed-column type detection:** `scale()`, `apply_scale()`, and `min_max_scale()` inspect only row 0 to check whether a column is numeric. If a later row contains a `std::string`, `num(r, c)` throws with the exact `r` and `c`.
4. **Target `y` is not scaled:** For MSE linear regression, scaling only `X` is sufficient for fast, stable gradient descent and keeps costs and predictions directly in real price units.
5. **Memory overhead of `Cell`:** `std::variant<double, std::string>` is 32 bytes per cell (4× a plain `double`). `Linear::optimise` avoids paying this overhead during training by flattening numeric features once into `std::vector<double>`.
6. **Global RNG reset:** `Table::test_train_split` calls `std::srand(255)` every invocation, producing deterministic splits while also resetting global `std::rand()` state.
7. **Unused code:** `Stats`'s two 2D scaling overloads and `src/Matrix.h` are currently unused.
8. **CSV assumptions:** `CSVReader::read_csv` expects unquoted fields in a seekable regular file, skips rows containing blank cells instead of imputing them, and lets `std::strtod` parse literal `"nan"`/`"inf"`.
