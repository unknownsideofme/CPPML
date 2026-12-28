# CPPML — Linear Regression from Scratch in C++17

A header-only C++17 machine-learning library built from scratch. It loads CSV datasets into a mixed-type table (`double` or `std::string`), handles train/test splitting and feature scaling without data leakage, fits linear regression weights with batch gradient descent (or closed-form OLS via LAPACK), fits logistic regression with L-BFGS + L2 regularization, and evaluates predictions with RMSE / log-loss.

All headers are `#pragma once`, header-only, and qualify standard library symbols with `std::`. Compile with `-std=c++17`.

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Core Concepts](#core-concepts)
3. [Build, Run & Debug](#build-run--debug)
4. [Datasets & Measured Performance](#datasets--measured-performance)
5. [Tests & Mutation Testing](#tests--mutation-testing)
6. [API Reference & Usage Examples](#api-reference--usage-examples)
   - [`src/csv_reader.h` — `CSVReader`](#srccsv_readerh--csvreader)
   - [`src/Table.h` — `Column` & `Table`](#srctableh--column--table)
   - [`src/Stats.h` — `Stats<T>`](#srcstatsh--statst)
   - [`src/Linear.h` — `Linear`](#srclinearh--linear)
   - [`src/Logistic.h` — `Logistic`](#srclogistich--logistic)
   - [`src/Classification.h` — `Classification`](#srcclassificationh--classification)
   - [`src/Matrix.h` — `Matrix<T>` (commented out)](#srcmatrixh--matrixt-commented-out)
7. [Complete End-to-End Example](#complete-end-to-end-example)
8. [Known Limits & Design Notes](#known-limits--design-notes)

---

## Project Structure

```
.
├── Makefile            # Build, test, mutate, and benchmark targets
├── .clangd             # Configures clangd with -std=c++17 (required for std::variant)
├── .gitignore
├── datasets/
│   ├── demo.csv        # 100-row purely numeric house-price sample (5 columns)
│   ├── housing.csv     # 20,640-row California Housing dataset (10 columns, 207 blank rows, 1 text column)
│   └── bank.csv        # 41,188-row bank marketing dataset (21 columns, ';' delimiter)
├── .github/
│   ├── dependabot.yml  # Weekly GitHub Actions dependency updates
│   └── workflows/      # Separate CI workflow per header + benchmark workflow
│       ├── csv_reader.yml
│       ├── table.yml
│       ├── stats.yml
│       ├── linear.yml
│       ├── logistic.yml
│       ├── classification.yml
│       └── benchmark.yml
├── test/               # Zero-dependency unit tests + mutation testers
│   ├── test_helpers.h
│   ├── test_csv_reader.cpp
│   ├── test_table.cpp
│   ├── test_stats.cpp
│   ├── test_linear.cpp
│   ├── test_logistic.cpp
│   ├── test_classification.cpp
│   ├── mutate_all.py   # Runs all 6 mutation suites (87/87 killed)
│   ├── mutate_csv_reader.py
│   ├── mutate_table.py
│   ├── mutate_stats.py
│   ├── mutate_linear.py
│   ├── mutate_logistic.py
│   └── mutate_classification.py
├── benchmark/          # C++ vs Python / NumPy / scikit-learn comparison
│   ├── bench_cpp.cpp
│   └── compare.py
├── runfiles/           # Driver sources and built binaries (lin, lapacke, logistic)
│   ├── lin.cpp
│   ├── logistic.cpp
│   └── lapacke.cpp
└── src/
    ├── csv_reader.h    # Single-read pointer-scanning CSV loader (custom delimiter + quote strip)
    ├── Table.h         # Column-major mixed-type table, encoding, range stats, splitting, scaling
    ├── Stats.h         # Templated static statistics and scaling utilities
    ├── Linear.h        # Batch gradient descent + LAPACK OLS linear regression
    ├── Logistic.h      # Column-major L-BFGS logistic regression (strong Wolfe + optional BLAS)
    ├── Classification.h # Binary confusion matrix, accuracy, precision, recall, F1
    └── Matrix.h        # Commented-out dot-product stub
```

All headers are self-contained: include only the ones you need. Each header `#include`s its own dependencies (e.g. `Table.h` includes `Stats.h`, `csv_reader.h` includes `Table.h`).

---

## Core Concepts

### Mixed-type `Table`

`Table` stores data **column-major**: one contiguous `std::vector<double>` per numeric column and one `std::vector<std::string>` per text column. This makes feature extraction and math cache-friendly (no `std::variant` unwrapping in the hot training loop) while still supporting mixed-type CSVs.

```cpp
using Column = std::variant<std::vector<double>, std::vector<std::string>>;
std::vector<Column> cols;           // one column per feature
std::map<std::string, size_t> col_name;  // header name -> column index
```

A column's type is decided at load time: if every parsed cell in that column is numeric, it stays `std::vector<double>`; the first non-numeric cell promotes the whole column to `std::vector<std::string>` (previous numeric rows are re-stringified). Rows with blank cells are dropped during load.

### The typical pipeline

```
CSV file
  ▼ CSVReader::read_csv(path, drop_cols)
Table (mixed double/string columns)
  ▼ data->test_train_split(&train, &test, 0.2)   [seed 255, reproducible]
train ─────────► split(last col) ─────────► X_train + y_train
test  ─────────► split(last col) ─────────► X_test  + y_test
  ▼ auto scaler = train.scale()            [z-score, computed on train only]
       test.apply_scale(scaler)            [apply train's mean/sd to test — no leakage]
  ▼ Linear model(&train, y_train)          [or Logistic]
  ▼ model.optimise(&train, y_train, 10000) [batch gradient descent]
  ▼ y_pred = model.predict(&test)
  ▼ Stats<double>::rmse(y_pred, y_test)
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

### Using the Makefile

```bash
make lin              # build ./lin (auto-selects Accelerate on macOS, OpenBLAS/LAPACKE on Linux)
make USE_MKL=1 lin    # build ./lin with Intel oneMKL on Linux x86_64
make lapacke          # build ./lapacke (closed-form OLS driver)
make test             # compile and run all 6 test suites with ASan + UBSan
make mutate           # run all 6 mutation suites (87/87 killed)
make bench            # run python3 benchmark/compare.py (C++ vs Python/sklearn)
make clean            # remove built binaries
```

The `make test` target builds and runs: `test_csv_reader`, `test_table`, `test_stats`, `test_linear`, `test_logistic`, `test_classification`. `test_linear` links LAPACK flags automatically; `Logistic.h` compiles standalone and enables `cblas_dgemv` acceleration when passed `-DUSE_BLAS` (used by `benchmark/compare.py`).

### Compiler Flags Used

- `-std=c++17`: required for `std::variant`, structured bindings (`auto [mean, sd]`), `std::get_if`, `std::clamp`.
- `-Wall -Wextra`: enables standard and stricter compile-time warnings.
- `-O3`: aggressive optimization (inlining, loop unrolling, SIMD auto-vectorization).
- `-g -fsanitize=address,undefined`: debug symbols plus runtime memory/UB checks (use instead of `-O3` when debugging).

---

## Datasets & Measured Performance

| Dataset | Raw Rows | Loaded Rows | Columns | Notes |
|---|---:|---:|---:|---|
| `datasets/demo.csv` | 100 | 100 | 5 | All numeric (`area_sqft,bedrooms,age_years,distance_to_city_km,price`) |
| `datasets/housing.csv` | 20,640 | 20,433 | 9 (or 10) | 207 rows have blank `total_bedrooms` (skipped); `ocean_proximity` is text (`NEAR BAY`, `INLAND`, `NEAR OCEAN`, `ISLAND`, `<1H OCEAN`); target `median_house_value` is column 8 |
| `datasets/bank.csv` | 41,188 | 41,188 | 21 (15 kept) | `;` delimiter; quoted strings; 6 extra macro/day cols dropped in `runfiles/logistic.cpp` & benchmarks; target `y` (`"no"`/`"yes"`) |

Benchmarks are listed directly under each utility section below, recorded on two platforms:
- **Linux x86_64 (CI):** `Mon 2026-12-28 08:59:36 UTC` — `Linux 7.0.0-1024-azure (x86_64) | INTEL(R) XEON(R) PLATINUM 8573C (4 cores) | GitHub Actions: ubuntu26 (20261214.36.1)`
- **Apple Silicon (local):** `Mon 2026-12-28 14:19:57 IST` — `Darwin 27.0.0 (arm64) | Apple M4 (10 cores) | local`

Jump to results:
- [`CSVReader::read_csv` benchmark](#benchmark--csvreaderread_csv)
- [`Table` `split+scale` benchmark](#benchmark--table-split--scale)
- [`Linear` training, prediction & RMSE benchmark](#benchmark--linear-regression-housingcsv)
- [`Logistic` training, prediction & classification metrics benchmark](#benchmark--logistic-regression-bankcsv)

Run locally (optional: install `pandas` to include `pandas.read_csv`):
```bash
make bench            # runs python3 benchmark/compare.py
```

### Optimization Progression (`housing.csv`)

| Optimization | `read_csv` | `split+scale` | `train` | `predict` |
|---|---:|---:|---:|---:|
| Initial `stringstream` + row-major `Cell` + `-O0` GD | ~24.7 ms | ~1.7 ms | ~9,672 ms | — |
| `-O3` + fused single-pass GD | 7.27 ms | 1.72 ms | 541.22 ms | 0.04 ms |
| + Columnar `Table` + fast decimal parser + col-major Accelerate OLS (Apple M4) | 2.35 ms | 0.32 ms | 0.63 ms | 0.00 ms |
| + GitHub Actions x86_64 Xeon (`ubuntu26`, OpenBLAS/LAPACKE) | 6.80 ms | 0.44 ms | 1.18 ms | 0.01 ms |

---

## Tests & Mutation Testing

Run unit tests (with sanitizers) and mutation tests locally via `Makefile`:

```bash
make test             # compile and run all 6 test suites with ASan + UBSan
make mutate           # run all 6 mutation suites (87/87 killed)
```

Each active header has its own workflow under `.github/workflows/` (`csv_reader.yml`, `table.yml`, `stats.yml`, `linear.yml`, `logistic.yml`, `classification.yml`) that runs unit tests under both `-g -fsanitize=address,undefined` and `-O3 -DNDEBUG`, followed by that header's mutation suite. (`linear.yml` and `benchmark.yml` install `liblapacke-dev libopenblas-dev` on Linux Intel/AMD runners.) `.github/dependabot.yml` checks GitHub Actions updates weekly.

`benchmark.yml` runs `benchmark/compare.py` on every push to `main`, PR, and manual trigger, and stores results in two places on GitHub:
1. **Actions → Benchmarks → run → Summary** (rendered inline on the run page via `$GITHUB_STEP_SUMMARY`).
2. **Actions → Benchmarks → run → Artifacts** (`benchmark-results-<sha>`, kept for 90 days as `benchmark_result.txt`).

---

## API Reference & Usage Examples

### `src/csv_reader.h` — `CSVReader`

Includes: `<algorithm>`, `<cstdlib>`, `<cstring>`, `<fstream>`, `<memory>`, `<stdexcept>`, `<string>`, `<vector>`, `"Table.h"`.

#### `static Table* read_csv(const std::string& path, const std::vector<std::string>& drop_cols = {}, char delim = ',')`

Reads a CSV file into a heap-allocated `Table` with mixed-type cells. The returned `Table*` owns the loaded rows — wrap it in `std::unique_ptr<Table>` so memory is freed automatically on exit or exception.

**Parameters:**
- `path`: path to a regular, seekable CSV file with a single header row.
- `drop_cols`: optional list of exact header column names to ignore while parsing (default `{}`).
- `delim`: field delimiter (default `','`). `'\n'`, `'\r'`, `'"'`, `'\0'` are rejected.

**Returns:** `Table*` (heap-allocated). Columns keep their header names in `col_name` (name → index). Rows with any blank cell are skipped entirely.

**How it works:**
1. Opens `path` with `std::ios::binary | std::ios::ate`, queries file size via `tellg()`, allocates one `std::string buf`, and reads the entire file in one call.
2. Returns an empty `Table` immediately if `buf.empty()`.
3. Parses the header line using `std::memchr` (stripping trailing `\r` for CRLF files), marks dropped columns, counts `keep_cols`, and populates `kept_names` → `col_name`.
4. Counts remaining `'\n'` characters and reserves capacity once.
5. Scans each non-blank line with pointers: strips surrounding quotes, skips blank/whitespace-only cells (drops the row), parses with a fast locale-free decimal parser (falls back to `std::strtod` for exponents or >15 significant digits), stores `double` when the whole cell is consumed, otherwise stores `std::string`.
6. Validates each kept row matches the first kept row's column count; throws otherwise.

**Exceptions:**
- `std::invalid_argument("invalid delimiter")` — `delim` is `'\n'`, `'\r'`, `'"'`, or `'\0'`.
- `std::runtime_error("cannot open ...")` — file cannot be opened (or is a directory).
- `std::runtime_error("cannot read size of ...")` — `tellg() < 0`.
- `std::runtime_error("failed reading ...")` — `file.read(...)` fails.
- `std::runtime_error("<path>:<line>: expected <expected> cols, got <got>")` — inconsistent row widths.

**Edge cases & limits:**
- Handles `\n`, `\r\n`, blank lines, trailing spaces/tabs after numbers, and files missing a final newline.
- Empty files and header-only files return an empty `Table`.
- Quoted fields with embedded commas/newlines are **not** supported (only outer quotes are stripped).
- `tellg()` assumes a seekable regular file (not a pipe or stdin).
- Non-numeric typos (e.g. `"12abc"`) are stored as `std::string` rather than rejected at load time.
- Literal `"nan"` / `"inf"` / `"-inf"` strings parse as IEEE-754 `double` via `std::strtod`.

#### Example 1 — Load a numeric CSV

```cpp
#include "src/csv_reader.h"
#include <iostream>
#include <memory>

int main() {
  std::unique_ptr<Table> data(CSVReader::read_csv("datasets/demo.csv"));
  // data->rowsize() == 100, data->colsize() == 5
  std::cout << "rows: " << data->rowsize()
            << ", cols: " << data->colsize() << "\n";
  std::cout << "first price: " << data->num(0, 4) << "\n";
}
```

#### Example 2 — Load with custom delimiter and dropped columns

```cpp
#include "src/csv_reader.h"
#include <memory>

int main() {
  // bank.csv uses ';' as delimiter; drop "job" and "y"
  std::unique_ptr<Table> t(CSVReader::read_csv("datasets/bank.csv",
                                                {"job", "y"}, ';'));
  // t->colsize() == 19, "job" and "y" removed from col_name
  if (t->col_name.count("age")) {
    std::cout << "age column index: " << t->col_name.at("age") << "\n";
  }
}
```

#### Example 3 — Keep text columns (mixed types)

```cpp
#include "src/csv_reader.h"
#include <memory>
#include <variant>

int main() {
  // No drop_cols -> ocean_proximity stays as a std::string column
  std::unique_ptr<Table> data(CSVReader::read_csv("datasets/housing.csv"));
  // data->colsize() == 10; col 9 holds std::string ("NEAR BAY", etc.)
  const auto& col = data->str_col(9);
  std::cout << "first location: " << col[0] << "\n";  // e.g. "NEAR BAY"
  data->head(5);   // prints both doubles and strings cleanly
}
```

#### Benchmark — `CSVReader::read_csv`

**Dataset:** `datasets/housing.csv` (20,433 loaded rows × 9 numeric columns, median of 5 runs, `-O3`)

- **Ubuntu (`ubuntu26`):** `Mon 2026-12-28 08:59:36 UTC` — `Linux 7.0.0-1024-azure (x86_64) | INTEL(R) XEON(R) PLATINUM 8573C (4 cores) | GitHub Actions: ubuntu26 (20261214.36.1)`

```text
Stage            Implementation                     Time    vs C++  Notes
--------------------------------------------------------------------------------------------
read_csv         C++ CSVReader (-O3)             6.80 ms     1.00x
read_csv         Python csv + numpy             55.46 ms     8.15x
```

- **Apple Silicon (M4):** `Mon 2026-12-28 14:19:57 IST` — `Darwin 27.0.0 (arm64) | Apple M4 (10 cores) | local`

```text
Stage            Implementation                     Time    vs C++  Notes
--------------------------------------------------------------------------------------------
read_csv         C++ CSVReader (-O3)             2.35 ms     1.00x
read_csv         Python csv + numpy             26.31 ms    11.20x
```

---

### `src/Table.h` — `Column` & `Table`

Includes: `<algorithm>`, `<cmath>`, `<cstddef>`, `<cstdlib>`, `<iostream>`, `<stdexcept>`, `<string>`, `<utility>`, `<variant>`, `<vector>`, `"Stats.h"`.

#### Type Alias

```cpp
using Column = std::variant<std::vector<double>, std::vector<std::string>>;
```

#### Public Members

- `std::vector<Column> cols;` — column-major storage: `cols[col]` holds either a `std::vector<double>` (numeric) or a `std::vector<std::string>` (text).
- `std::map<std::string, size_t> col_name;` — header name → column index (populated by `CSVReader`; set manually when building tables by hand).

#### Inspection & Access

| Method | Signature | Description | Complexity | Throws |
|---|---|---|---|---|
| `isEmpty` | `bool isEmpty() const` | `rowsize() == 0` | O(1) | none |
| `colsize` | `size_t colsize() const` | number of columns | O(1) | none |
| `rowsize` | `size_t rowsize() const` | number of rows (size of first column) | O(1) | 0 when empty |
| `size` | `size_t size() const` | `rowsize() * colsize()` | O(1) | 0 when empty |
| `is_numeric` | `bool is_numeric(size_t c) const` | `true` if column `c` holds `std::vector<double>` | O(1) | `std::out_of_range` if `c >= colsize()` |
| `num_col` | `std::vector<double>& num_col(size_t c)` | mutable reference to numeric column `c` | O(1) | `std::out_of_range` / `std::runtime_error` |
| `num_col` | `const std::vector<double>& num_col(size_t c) const` | const reference to numeric column `c` | O(1) | `std::out_of_range` / `std::runtime_error` |
| `str_col` | `const std::vector<std::string>& str_col(size_t c) const` | const reference to string column `c` | O(1) | `std::out_of_range` / `std::runtime_error` |
| `num` | `double num(size_t r, size_t c) const` | extract `double` from cell `(r, c)` | O(1) | `std::out_of_range` (col or row) / `std::runtime_error` (non-numeric) |

#### Example — Build a table by hand and inspect it

```cpp
#include "src/Table.h"
#include <iostream>

int main() {
  Table t;
  t.cols = {std::vector<double>{1.5, -2.0, 3.0},
            std::vector<std::string>{"NEAR BAY", "INLAND", "NEAR OCEAN"}};
  t.col_name = {{"dist", 0}, {"loc", 1}};

  std::cout << "rows=" << t.rowsize() << " cols=" << t.colsize() << "\n";
  std::cout << "col 0 numeric? " << t.is_numeric(0) << "\n";   // 1 (true)
  std::cout << "col 1 numeric? " << t.is_numeric(1) << "\n";   // 0 (false)
  std::cout << "dist[0]=" << t.num(0, 0) << "\n";              // 1.5
  std::cout << "loc[0]=" << t.str_col(1)[0] << "\n";           // NEAR BAY
  std::cout << "by name: dist index = " << t.col_name.at("dist") << "\n";

  // Out-of-bounds column throws
  try { (void)t.is_numeric(5); }
  catch (const std::out_of_range& e) { std::cerr << e.what() << "\n"; }
}
```

#### Column & Row Range Statistics

All 6 methods operate over an **inclusive** range `[l, r]`, unwrap cells with `num(...)`, and use population counts (`r - l + 1`).

| Method | Signature | Description | Complexity |
|---|---|---|---|
| `colmax` | `double colmax(int idx, size_t l, size_t r)` | max of column `idx` in rows `[l, r]` | O(r−l+1) |
| `colmin` | `double colmin(int idx, size_t l, size_t r)` | min of column `idx` in rows `[l, r]` | O(r−l+1) |
| `colmean` | `double colmean(int idx, size_t l, size_t r)` | mean of column `idx` in rows `[l, r]` | O(r−l+1) |
| `rowmax` | `double rowmax(int idx, size_t l, size_t r)` | max of row `idx` in cols `[l, r]` | O(r−l+1) |
| `rowmin` | `double rowmin(int idx, size_t l, size_t r)` | min of row `idx` in cols `[l, r]` | O(r−l+1) |
| `rowmean` | `double rowmean(int idx, size_t l, size_t r)` | mean of row `idx` in cols `[l, r]` | O(r−l+1) |

**Throws:** `std::out_of_range("Index out of bounds")` on invalid `idx`, `l > r`, or out-of-bounds `r`; `std::runtime_error` from `num()` if any visited cell is a `std::string`.

#### Example — Range statistics

```cpp
#include "src/csv_reader.h"
#include <iostream>
#include <memory>

int main() {
  std::unique_ptr<Table> t(CSVReader::read_csv("datasets/demo.csv"));
  // 100 rows x 5 cols
  std::cout << "bedrooms min: " << t->colmin(1, 0, 99) << "\n";
  std::cout << "bedrooms max: " << t->colmax(1, 0, 99) << "\n";
  std::cout << "price mean (all rows): " << t->colmean(4, 0, 99) << "\n";
  std::cout << "row 0 mean (cols 0..4): " << t->rowmean(0, 0, 4) << "\n";
}
```

#### Column Extraction — `split(int idx)`

Moves column `idx` out of `cols` as a `std::vector<double>` and erases that single column entry from `cols` (O(1) column move; commonly used to pull out the target vector `y`).

**Throws:** `std::out_of_range` if `idx < 0 || idx >= colsize()`; `std::runtime_error` from `num_col()` if column `idx` is a `std::string`.

#### Example — Split off the target column

```cpp
#include "src/csv_reader.h"
#include <iostream>
#include <memory>

int main() {
  std::unique_ptr<Table> data(CSVReader::read_csv("datasets/demo.csv"));
  // last column (index 4) is the target "price"
  auto y = data->split(static_cast<int>(data->colsize()) - 1);
  // data now has 4 columns (features), y holds all 100 prices
  std::cout << "features left: " << data->colsize() << "\n";
  std::cout << "first target: " << y[0] << "\n";
}
```

#### Feature Scaling — `scale()` and `apply_scale()`

**`std::vector<std::pair<double, double>> scale()`**

Z-score standardization: $x' = \frac{x - \mu}{\sigma}$, where $\mu$ = mean and $\sigma = \sqrt{\frac{1}{m}\sum (x_i - \mu)^2}$ (population std dev).

- Computes `{mean, sd}` for each numeric column (`is_numeric(j)`), storing `{0.0, 0.0}` for string columns.
- Calls `apply_scale(stats)` to transform the table in place, and returns `stats`.
- Constant columns (`sd == 0.0`) are replaced with `0.0` (avoids division by zero / `NaN`).
- Empty table returns a zero-filled `stats` vector without error.
- Complexity O(rows × cols) time, O(cols) extra space.

**`void apply_scale(const std::vector<std::pair<double, double>>& stats)`**

Applies precomputed `{mean, sd}` pairs to numeric columns in place. Use `train.scale()`'s return value on `test` (or future unseen inputs) to **prevent data leakage**.

- Skips string columns (`!is_numeric(j)`); writes `0.0` when `sd == 0.0`.
- Empty table: no-op.
- Throws `std::invalid_argument("scaler column mismatch")` if `stats.size() != colsize()`.
- Complexity O(rows × cols) time, O(1) extra space.

**`void min_max_scale()`**

Min-max scaling: $x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}} \in [0, 1]$.

- Scales each numeric column in place; skips string columns.
- Constant columns (`max == min`) replaced with `0.0`.
- Empty table: no-op.
- **Limit:** does not return `{min, max}` stats for scaling a separate test set (unlike `scale()`).

#### Example — Scale train, apply to test (no leakage)

```cpp
#include "src/csv_reader.h"
#include <iostream>
#include <memory>

int main() {
  std::unique_ptr<Table> data(CSVReader::read_csv("datasets/housing.csv", {"ocean_proximity"}));
  Table train, test;
  data->test_train_split(&train, &test, 0.2);

  auto y_train = train.split(static_cast<int>(train.colsize()) - 1);
  auto y_test  = test.split(static_cast<int>(test.colsize()) - 1);

  // compute mean/sd on train ONLY
  auto scaler = train.scale();   // vector of {mean, sd} per column
  // apply train's scaler to test (prevents data leakage)
  test.apply_scale(scaler);

  // now train and test are both z-scored using train's statistics
}
```

#### Random Train/Test Splitting

**`size_t rand_int(size_t lower, size_t upper) const`**

Returns `std::rand() % (upper - lower + 1) + lower` (inclusive range `[lower, upper]`). Throws `std::invalid_argument` if `lower > upper`.

**`void test_train_split(Table* train, Table* test, double ratio)`**

Splits the table into train and test subsets using a fixed seed `255` for reproducible splits.

1. Seeds `std::srand(255)` and pre-allocates typed destination columns in `test->cols` for `test_size = static_cast<size_t>(rowsize() * ratio)`.
2. Generates random swap indices once in `[0, rem - 1]`.
3. Swap-and-pops every column in lockstep into `test->cols`.
4. If `train != this`, moves remaining columns into `train->cols`.

Complexity O(test_size × cols) element moves (no vector shifts).

**Throws:**
- `std::invalid_argument("null table pointer")` if `!train || !test`.
- `std::invalid_argument("test must be distinct from source and train")` if `test == this || test == train`.
- `std::invalid_argument("ratio must be in [0, 1]")` if `ratio < 0.0 || ratio > 1.0`.

**Limit:** calls `std::srand(255)`, which resets the global C RNG state on every split.

#### Example — Train/test split with mixed types

```cpp
#include "src/csv_reader.h"
#include <iostream>
#include <memory>

int main() {
  std::unique_ptr<Table> data(CSVReader::read_csv("datasets/demo.csv"));
  Table train, test;
  data->test_train_split(&train, &test, 0.2);   // 80/20, seed 255

  std::cout << "train rows: " << train.rowsize() << "\n";  // 80
  std::cout << "test rows:  " << test.rowsize() << "\n";   // 20
  std::cout << "source empty: " << data->isEmpty() << "\n"; // 1 (moved out)

  // Mixed-type columns (double + string) stay aligned during split
  Table mt, mtr, mte;
  mt.cols = {std::vector<double>{1.0, 2.0, 3.0, 4.0},
             std::vector<std::string>{"s1", "s2", "s3", "s4"}};
  mt.test_train_split(&mtr, &mte, 0.5);
  // mtr and mte each have 2 rows; string labels stay aligned with their numbers
}
```

#### Printing — `head()` and `tail()`

**`void head(size_t n = 25) const`** — prints the first `min(n, rowsize())` rows as CSV to `std::cout`.
**`void tail(size_t n = 25) const`** — prints the last `min(n, rowsize())` rows as CSV to `std::cout`.

Both are safe for empty tables, `n == 0`, or `rowsize() < n`. If `col_name` is non-empty, a header row is printed first. Uses `std::visit` to print `double` or `std::string`.

#### Example — head / tail with column names

```cpp
#include "src/Table.h"
#include <iostream>

int main() {
  Table t;
  t.cols = {std::vector<double>{1.0, 2.0},
            std::vector<std::string>{"NEAR BAY", "INLAND"}};
  t.col_name = {{"id", 0}, {"loc", 1}};

  t.head(1);   // id,loc\n1,NEAR BAY\n
  t.tail(1);   // id,loc\n2,INLAND\n
  t.head(0);   // (nothing)
  t.tail(100); // clamps to rowsize(); prints both rows
}
```

#### Flattening — `flatten_row_major()` and `flatten_col_major()`

**`std::vector<double> flatten_row_major() const`** — row-major flatten: `ans[i * n + j] = col_j[i]`. Throws `std::runtime_error` if any column is non-numeric.

**`std::vector<double> flatten_col_major() const`** — column-major flatten: `ans[j * m + i] = col_j[i]` (pure `std::copy_n` per column, zero transpose). Throws `std::runtime_error` if any column is non-numeric.

Used by `Logistic::train()` (when `-DUSE_BLAS` is enabled) to build a contiguous column-major feature matrix for `cblas_dgemv`.

#### Example — flatten

```cpp
#include "src/Table.h"
#include <iostream>
#include <vector>

int main() {
  Table t;
  t.cols = {std::vector<double>{1.0, 3.0},
            std::vector<double>{2.0, 4.0}};

  // row-major: {1, 2, 3, 4}
  auto row_major = t.flatten_row_major();
  // column-major: {1, 3, 2, 4}
  auto col_major = t.flatten_col_major();

  std::cout << "row-major:  ";
  for (double v : row_major) std::cout << v << " ";   // 1 2 3 4
  std::cout << "\ncolumn-major: ";
  for (double v : col_major) std::cout << v << " ";   // 1 3 2 4
  std::cout << "\n";
}
```

#### Categorical Encoding — `one_hot_encode()` and `label_encode()`

**`void one_hot_encode(const std::vector<size_t>& target_idxs = {}, const std::vector<std::string>& target_names = {})`**

Replaces each target column with K binary (0.0/1.0) one-hot columns. Works for `double` or `std::string` source columns. Uses `std::visit` + `unordered_map` (one lookup per row) for O(m) average time per column.

- If both `target_idxs` and `target_names` are empty, no-op.
- Column references can be mixed index + name (including duplicates); they are resolved, sorted descending, de-duplicated, then replaced in place.
- `col_name` indices are updated: removed columns are erased, columns after the insertion point are shifted by `k − 1`.
- Throws `std::out_of_range` for OOB index or unknown name (without mutating the table when the error occurs during resolution).

**`void label_encode(const std::vector<size_t>& target_idxs = {}, const std::vector<std::string>& target_names = {})`**

Replaces each target column in place with a single numeric column of integer IDs (0, 1, 2, …). Imposes an arbitrary ordering; prefer `one_hot_encode()` for linear regression.

**`void drop_cols(const std::vector<size_t>& target_idxs = {}, const std::vector<std::string>& target_names = {})`**

Drops the target columns (mixed index + name supported), sorted descending and de-duplicated. `col_name` indices are updated for the remaining columns. Throws `std::out_of_range` for OOB index or unknown name (without mutating when the error occurs during resolution).

**`void drop_rows(const std::vector<size_t>& target_rows)`**

Removes the target rows from every column in place. Throws `std::out_of_range` if any `r >= rowsize()`.

#### Example — one-hot encode, label encode, drop

```cpp
#include "src/Table.h"
#include <iostream>
#include <vector>

int main() {
  Table t;
  t.cols = {std::vector<double>{1.0, 2.0, 3.0, 4.0},     // col 0: numeric
            std::vector<std::string>{"a", "b", "a", "c"}, // col 1: text -> one-hot
            std::vector<double>{10.0, 20.0, 30.0, 40.0}}; // col 2: numeric
  t.col_name = {{"num1", 0}, {"cat", 1}, {"num2", 2}};

  // one-hot encode column "cat" (index 1) by name
  t.one_hot_encode({}, {"cat"});
  // now: num1 | cat=a | cat=b | cat=c | num2  (5 cols)
  std::cout << "cols after one-hot: " << t.colsize() << "\n"; // 5
  std::cout << "num2 shifted to: " << t.col_name.at("num2") << "\n"; // 4

  // label encode a fresh text column
  Table l;
  l.cols = {std::vector<std::string>{"no", "yes", "no"},
            std::vector<double>{5.0, 6.0, 7.0}};
  l.label_encode({0});   // col 0 -> {0, 1, 0}
  std::cout << "label col 0: ";
  for (double v : l.num_col(0)) std::cout << v << " "; // 0 1 0
  std::cout << "\n";

  // drop a column
  l.drop_cols({1});  // drop the numeric col at index 1
  std::cout << "cols after drop: " << l.colsize() << "\n"; // 1
}
```

#### Benchmark — `Table` `split` + `scale`

**Dataset:** `datasets/housing.csv` (80/20 split, target extraction, train z-score fit + test transform, median of 5 runs, `-O3`)

- **Ubuntu (`ubuntu26`):** `Mon 2026-12-28 08:59:36 UTC` — `Linux 7.0.0-1024-azure (x86_64) | INTEL(R) XEON(R) PLATINUM 8573C (4 cores) | GitHub Actions: ubuntu26 (20261214.36.1)`

```text
Stage            Implementation                     Time    vs C++  Notes
--------------------------------------------------------------------------------------------
split+scale      C++ Table (-O3)                 0.44 ms     1.00x
split+scale      NumPy permutation+zscore        3.48 ms     7.88x
split+scale      sklearn split+Scaler            5.46 ms    12.34x
```

- **Apple Silicon (M4):** `Mon 2026-12-28 14:19:57 IST` — `Darwin 27.0.0 (arm64) | Apple M4 (10 cores) | local`

```text
Stage            Implementation                     Time    vs C++  Notes
--------------------------------------------------------------------------------------------
split+scale      C++ Table (-O3)                 0.32 ms     1.00x
split+scale      NumPy permutation+zscore        0.86 ms     2.73x
split+scale      sklearn split+Scaler            1.49 ms     4.71x
```

---

### `src/Stats.h` — `Stats<T>`

Includes: `<cmath>`, `<cstddef>`, `<stdexcept>`, `<vector>`.

Class template where **every method is `static`**. Call using an explicit type argument, e.g. `Stats<double>::rmse(y_pred, y_test)`.

> **Warning:** Instantiating `Stats<int>` causes integer truncation in `mean`, `variance`, `std_deviation`, scaling, and `rmse`. Use `double` or `float`.

| Method | Signature | Formula / Behavior | Complexity | Edge Cases / Throws |
|---|---|---|---|---|
| `mean` | `static T mean(std::vector<T>& vec)` | $\frac{1}{n}\sum x_i$ | O(n) | throws `std::invalid_argument("empty vector")` on empty |
| `variance` | `static T variance(std::vector<T>& vec)` | Population variance $\frac{1}{n}\sum (x_i - \mu)^2$ | O(n) | throws on empty; two passes via `mean` |
| `std_deviation` | `static T std_deviation(std::vector<T>& vec)` | $\sqrt{\text{variance}(\text{vec})}$ | O(n) | throws on empty |
| `min_max_scaling` (1D) | `static void min_max_scaling(std::vector<T>& vec)` | In-place $\frac{x - \min}{\max - \min} \in [0,1]$ | O(n) | empty → no-op; `max == min` → all `T(0)` |
| `min_max_scaling` (2D) | `static void min_max_scaling(std::vector<std::vector<T>>& vec, size_t col)` | In-place min-max on column `col` of a 2D numeric vector | O(rows) | empty → no-op; OOB col → `std::out_of_range`; `max == min` → `T(0)` |
| `std_scaling` (1D) | `static void std_scaling(std::vector<T>& vec)` | In-place $\frac{x - \mu}{\sigma}$ | O(n) | empty → no-op; `sd == 0` → all `T(0)` |
| `std_scaling` (2D) | `static void std_scaling(std::vector<std::vector<T>>& vec, size_t col)` | In-place z-score on column `col` of a 2D numeric vector | O(rows) | empty → no-op; OOB col → `std::out_of_range`; `sd == 0` → `T(0)` |
| `rmse` | `static T rmse(const std::vector<T>& y_pred, const std::vector<T>& y_true)` | $\sqrt{\frac{1}{n}\sum (y_{\text{pred},i} - y_{\text{true},i})^2}$ | O(n) | empty or size mismatch → `std::invalid_argument` |

#### Example — Stats

```cpp
#include "src/Stats.h"
#include <iostream>
#include <vector>
#include <cmath>

int main() {
  std::vector<double> v{1.0, 3.0};
  std::cout << "mean: " << Stats<double>::mean(v) << "\n";           // 2
  std::cout << "var:  " << Stats<double>::variance(v) << "\n";       // 1
  std::cout << "sd:   " << Stats<double>::std_deviation(v) << "\n";  // 1

  // RMSE
  std::vector<double> pred{1.0, 2.0}, true_{1.0, 6.0};
  std::cout << "rmse: " << Stats<double>::rmse(pred, true_) << "\n"; // sqrt(8)

  // Min-max scale in place
  std::vector<double> scale_me{10.0, 20.0, 30.0};
  Stats<double>::min_max_scaling(scale_me);
  // scale_me == {0, 0.5, 1}

  // Z-score scale in place
  std::vector<double> z_me{1.0, 3.0};
  Stats<double>::std_scaling(z_me);
  // z_me == {-1, 1}

  // Mismatched sizes throw
  try { Stats<double>::rmse({1.0}, {1.0, 2.0}); }
  catch (const std::invalid_argument& e) { std::cerr << e.what() << "\n"; }
}
```

---

### `src/Linear.h` — `Linear`

Includes: `<algorithm>`, `<iostream>`, `<limits>`, `<stdexcept>`, `<string>`, `<vector>`, `"Table.h"`.

Models the linear hypothesis:

$$h(x) = w_0 + w_1 x_0 + w_2 x_1 + \dots + w_n x_{n-1}$$

- `n` — number of input features (`x->colsize()`).
- `w` — weight vector of length `n + 1` (`w[0]` is bias/intercept; `w[1..n]` are feature weights), initialized to `0.0`.
- `lr` — learning rate, fixed at `0.01` (tuned for scaled features).

#### `Linear(Table* x, const std::vector<double>& y)`

Initializes the model. `x` must not be null and `x->rowsize() == y.size()`.

**Throws:** `std::invalid_argument` on null `x` or row/label mismatch.

#### `std::vector<double> predict(Table* x)`

Computes predictions $h(x)$ for every row using current weights. Column-major: outer loop over features, inner over rows (SIMD-friendly).

**Throws:** `std::invalid_argument` on null `x` or feature-count mismatch (`x->colsize() != n`); `std::runtime_error` from `num()` if any feature cell is non-numeric.

#### `double cost(const std::vector<double>& h, const std::vector<double>& y)`

Half mean squared error: $J(w) = \frac{1}{2m}\sum (h_i - y_i)^2$. To convert `cost` to RMSE: $\text{RMSE} = \sqrt{2 \cdot \text{cost}}$.

**Throws:** `std::invalid_argument` if `h.empty()` or `h.size() != y.size()`.

#### `std::vector<double> gradient(Table* x, const std::vector<double>& h, const std::vector<double>& y)`

Computes partial derivatives $\frac{\partial J}{\partial w_0} = \frac{1}{m}\sum (h_i - y_i)$ and $\frac{\partial J}{\partial w_{j+1}} = \frac{1}{m}\sum (h_i - y_i)\, x_{i,j}$. Provided standalone; `optimise()` fuses this into its hot loop.

**Throws:** `std::invalid_argument` on null `x` or invalid dimensions.

#### `void optimise(Table* x, const std::vector<double>& y, int epochs)`

Batch gradient descent:
1. Validates non-null `x`, `epochs >= 0`, `m > 0`, `m == y.size()`, `x->colsize() == n`.
2. Flattens `x->table` **once** into a contiguous `std::vector<double> flat(m * n)` so the hot loop does zero `std::variant` unwrapping.
3. Allocates `grad(n + 1)` once outside the loop; initializes `best_cost = +∞`, `best_w = w`.
4. Each epoch: one pass over `flat` computing `pred`, `err`, squared-error total, and `grad[0..n]` simultaneously.
5. Saves `best_w` whenever `cur_cost < best_cost` (`NaN < best_cost` is always false, so `NaN` never overwrites `best_w`).
6. Updates `w[i] -= lr * (grad[i] / m)`.
7. Redraws an in-place 30-character `[===...] 100%` progress bar via `\r` + `std::flush` only when the integer percentage changes.
8. Prints trailing `\n` if `epochs > 0`, restores `w = best_w`.

**Throws:** `std::invalid_argument` on null `x`, negative `epochs`, or invalid dimensions; `std::runtime_error` from `num()` on non-numeric cells.

**Important:** `Linear` uses fixed `lr = 0.01`, which assumes features are scaled (`train.scale()`). Calling `optimise()` on unscaled features with large magnitudes will diverge to `NaN`/`inf`.

#### `void train(Table* x, const std::vector<double>& y)`

Closed-form OLS via column-major QR using LAPACK `dgels_` (Apple Accelerate on macOS, OpenBLAS/LAPACKE on Linux, Intel oneMKL with `USE_MKL`). Builds the design matrix `A` with a bias column of `1.0s`, solves least squares, and assigns the first `cols` entries of the solution to `w`.

**Throws:** `std::invalid_argument` on null `x` or invalid dimensions; `std::runtime_error` if `dgels_` fails.

#### Example — Linear regression end-to-end

```cpp
#include "src/csv_reader.h"
#include "src/Linear.h"
#include "src/Stats.h"
#include <iostream>
#include <memory>

int main() {
  // 1. Load and split
  std::unique_ptr<Table> data(CSVReader::read_csv("datasets/demo.csv"));
  Table train, test;
  data->test_train_split(&train, &test, 0.2);

  auto y_train = train.split(static_cast<int>(train.colsize()) - 1);
  auto y_test  = test.split(static_cast<int>(test.colsize()) - 1);

  // 2. Scale (train only), then apply to test
  auto scaler = train.scale();
  test.apply_scale(scaler);

  // 3. Train with batch gradient descent
  Linear model(&train, y_train);
  model.optimise(&train, y_train, 10000);   // prints progress bar

  // 4. Evaluate
  auto y_pred = model.predict(&test);
  double rmse = Stats<double>::rmse(y_pred, y_test);
  std::cout << "test RMSE: " << rmse << "\n";
}
```

#### Example — Closed-form OLS with LAPACK (no training loop)

```cpp
#include "src/csv_reader.h"
#include "src/Linear.h"
#include <iostream>
#include <memory>

int main() {
  std::unique_ptr<Table> data(CSVReader::read_csv("datasets/demo.csv"));
  Table train, test;
  data->test_train_split(&train, &test, 0.2);

  auto y_train = train.split(static_cast<int>(train.colsize()) - 1);
  auto y_test  = test.split(static_cast<int>(test.colsize()) - 1);

  Linear model(&train, y_train);
  model.train(&train, y_train);   // closed-form OLS via dgels_, instant

  auto y_pred = model.predict(&test);
  std::cout << "OLS test cost: " << model.cost(y_pred, y_test) << "\n";
}
```

#### Benchmark — Linear Regression (`housing.csv`)

**Dataset:** `datasets/housing.csv` (80/20 shared split, 10,000 epochs, `lr = 0.01`, median of 5 runs, `-O3`)

- **Ubuntu (`ubuntu26`):** `Mon 2026-12-28 08:59:36 UTC` — `Linux 7.0.0-1024-azure (x86_64) | INTEL(R) XEON(R) PLATINUM 8573C (4 cores) | GitHub Actions: ubuntu26 (20261214.36.1)`

```text
Stage            Implementation                     Time    vs C++  Notes
--------------------------------------------------------------------------------------------
train            C++ batch GD (10000)          621.40 ms     1.00x  epochs=10000
train            C++ LAPACKE (OLS)               1.18 ms    0.002x  closed-form
train            NumPy batch GD (10000)       1180.45 ms     1.90x  epochs=10000
train            NumPy lstsq (OLS)               1.27 ms    0.002x  closed-form
train            sklearn LinearRegression        2.56 ms    0.004x  closed-form

predict (test)   C++ Linear::predict             0.01 ms     1.00x
predict (test)   NumPy matvec (GD)               0.01 ms     1.56x
predict (test)   sklearn predict                 0.11 ms    16.64x
```

Shared-split RMSE comparison (80/20 split, identical rows):

```text
Model                        Train RMSE     Test RMSE   Test vs C++
--------------------------------------------------------------------
C++ batch GD (10000)           69193.69      71053.65         +0.00
C++ LAPACKE (OLS)              69189.52      71039.26        -14.39
NumPy batch GD (10000)         69193.69      71053.65         -0.00
NumPy lstsq (OLS)              69189.52      71039.26        -14.39
sklearn LinearRegression       69189.52      71039.26        -14.39
```

- **Apple Silicon (M4):** `Mon 2026-12-28 14:19:57 IST` — `Darwin 27.0.0 (arm64) | Apple M4 (10 cores) | local`

```text
Stage            Implementation                     Time    vs C++  Notes
--------------------------------------------------------------------------------------------
train            C++ batch GD (10000)          562.63 ms     1.00x  epochs=10000
train            C++ LAPACKE (OLS)               0.63 ms    0.001x  closed-form
train            NumPy batch GD (10000)        771.02 ms     1.37x  epochs=10000
train            NumPy lstsq (OLS)               0.71 ms    0.001x  closed-form
train            sklearn LinearRegression        1.07 ms    0.002x  closed-form

predict (test)   C++ Linear::predict             0.00 ms     1.00x
predict (test)   NumPy matvec (GD)               0.01 ms     2.76x
predict (test)   sklearn predict                 0.07 ms    17.20x
```

Shared-split RMSE comparison (80/20 split, identical rows):

```text
Model                        Train RMSE     Test RMSE   Test vs C++
--------------------------------------------------------------------
C++ batch GD (10000)           69286.86      70902.18         +0.00
C++ LAPACKE (OLS)              69284.17      70859.54        -42.63
NumPy batch GD (10000)         69286.86      70902.17         -0.01
NumPy lstsq (OLS)              69284.17      70859.54        -42.63
sklearn LinearRegression       69284.17      70859.54        -42.63
```

---

### `src/Logistic.h` — `Logistic`

Includes: `<algorithm>`, `<cmath>`, `<stdexcept>`, `<string>`, `<vector>`, `"Table.h"` (plus `<Accelerate/Accelerate.h>`, `<mkl_cblas.h>`, or `<cblas.h>` only when compiled with `-DUSE_BLAS`).

Logistic regression with binary cross-entropy loss, L2 regularization, and a column-major L-BFGS optimizer (two-loop recursion + strong Wolfe line search).

- `n` — number of input features.
- `lambda` — L2 penalty strength (`lambda = 1 / C` to match sklearn convention); `lambda = 0` disables regularization. The bias weight `w[0]` is **not** penalized.
- `w` — weight vector of length `n + 1`, initialized to `0.0`.

#### `Logistic(Table* x, const std::vector<double>& y, double lambda = 1.0)`

`x` must not be null; `x->rowsize() == y.size()`; every label must be `0.0` or `1.0`; `lambda` must be finite and `>= 0`.

**Throws:** `std::invalid_argument` on null `x`, row/label mismatch, non-binary label, or invalid `lambda`.

#### `static double sigmoid(double z)`

Overflow-safe sigmoid: uses `1 / (1 + exp(-z))` for `z >= 0`, and `exp(z) / (1 + exp(z))` for `z < 0`. `sigmoid(1000) == 1.0`, `sigmoid(-1000) == 0.0`, both finite.

#### `const std::vector<double>& weights() const`

Returns the current weight vector (length `n + 1`).

#### `std::vector<double> predict_proba(Table* x) const`

Column-major probability prediction: computes $z = w_0 + \sum w_j x_j$, then applies `sigmoid(z)`.

**Throws:** `std::invalid_argument` on null `x` or feature-count mismatch.

#### `std::vector<double> predict(Table* x, double threshold = 0.5) const`

Returns binary predictions: `1.0` if `predict_proba >= threshold`, else `0.0`.

#### `double cost(const std::vector<double>& h, const std::vector<double>& y) const`

Mean binary cross-entropy (matches `sklearn.metrics.log_loss`). Clamps probabilities to `[1e-15, 1 - 1e-15]` to avoid `log(0)`.

**Throws:** `std::invalid_argument` on size mismatch, non-binary `y`, or non-finite `h[i]`.

#### `std::vector<double> gradient(Table* x, const std::vector<double>& h, const std::vector<double>& y) const`

Unregularized data-only mean gradient (matching `cost()`; `train()` adds the L2 term).

#### `void train(Table *x, const std::vector<double>& y, int max_iter = 100, double tol = 1e-4, size_t m_hist = 10)`

Fits weights via column-major L-BFGS:
- 3-step column-major pass (`z = X * w`, single shared `std::exp(-fabs(z))` for `log1p` and `sigmoid`, `grad = X^T * err`). Uses `cblas_dgemv` on `flatten_col_major()` when compiled with `-DUSE_BLAS`, or contiguous column loops with zero extra dependencies otherwise.
- Early-stops when the **mean** gradient infinity norm (`||g||_inf / m`) falls below `tol`, matching `sklearn`'s `tol` scaling.
- Fixed ring buffer for the last `m_hist` `(s, y)` pairs; falls back to steepest descent if numerical noise breaks descent.
- Uses textbook **strong Wolfe line search** (Nocedal & Wright Alg. 3.5 + 3.6 with bisection `zoom`, `c1 = 1e-4`, `c2 = 0.9`, `a_max = 64.0`).
- Throws `std::runtime_error("non-finite loss in train()")` or `("non-finite gradient in train()")` on divergence.

**Throws:** `std::invalid_argument` on null `x`, empty input, invalid dimensions, `max_iter < 0`, `tol < 0`, `m_hist == 0`, or non-binary labels.

#### Example — Logistic regression on a separable toy dataset

```cpp
#include "src/Logistic.h"
#include <iostream>
#include <vector>

int main() {
  // 2 features, 8 rows, linearly separable
  Table x;
  x.cols = {
    std::vector<double>{-3.0, -2.0, -1.5, -1.0, 1.0, 1.5, 2.0, 3.0},
    std::vector<double>{-1.0,  0.5, -0.5,  1.0, -1.0, 0.5, -0.5, 1.0},
  };
  std::vector<double> y{0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0};

  Logistic m(&x, y, 1.0);   // lambda = 1 (L2 regularization)
  double c0 = m.cost(m.predict_proba(&x), y);
  m.train(&x, y);           // L-BFGS, default max_iter=100
  double c1 = m.cost(m.predict_proba(&x), y);

  std::cout << "loss before: " << c0 << "\n";
  std::cout << "loss after:  " << c1 << "\n";
  std::cout << "predictions: ";
  for (double p : m.predict(&x)) std::cout << p << " "; // 0 0 0 0 1 1 1 1
  std::cout << "\n";
  std::cout << "weights: w0=" << m.weights()[0]
            << " w1=" << m.weights()[1]
            << " w2=" << m.weights()[2] << "\n";
}
```

#### Example — Logistic regression with custom threshold and unregularized

```cpp
#include "src/Logistic.h"
#include <iostream>
#include <vector>

int main() {
  Table x;
  x.cols = {std::vector<double>{1.0, 2.0, 3.0}};
  std::vector<double> y{0.0, 0.0, 1.0};

  // lambda = 0 -> no regularization (stays finite on separable data)
  Logistic m(&x, y, 0.0);
  m.train(&x, y, 100);

  auto proba = m.predict_proba(&x);
  auto hard  = m.predict(&x, 0.5);      // default threshold 0.5
  auto soft  = m.predict(&x, 0.3);      // lower threshold -> more 1s

  std::cout << "proba:  ";
  for (double p : proba) std::cout << p << " ";
  std::cout << "\nthreshold 0.5: ";
  for (double p : hard) std::cout << p << " ";
  std::cout << "\nthreshold 0.3: ";
  for (double p : soft) std::cout << p << " ";
  std::cout << "\n";
}
```

#### Example — Logistic regression on real data (housing -> binary classification)

```cpp
#include "src/csv_reader.h"
#include "src/Logistic.h"
#include <iostream>
#include <memory>

int main() {
  std::unique_ptr<Table> t(CSVReader::read_csv("datasets/housing.csv", {"ocean_proximity"}));
  auto prices = t->split(static_cast<int>(t->colsize()) - 1);
  std::vector<double> y(prices.size());
  for (size_t i = 0; i < prices.size(); i++)
    y[i] = (prices[i] > 200000.0) ? 1.0 : 0.0;  // expensive vs not
  t->scale();   // z-score features

  Logistic m(t.get(), y, 1.0);
  m.train(t.get(), y, 100, 1e-6, 10);

  auto pred = m.predict(t.get());
  size_t correct = 0;
  for (size_t i = 0; i < y.size(); i++)
    if (pred[i] == y[i]) correct++;
  double acc = static_cast<double>(correct) / y.size();
  std::cout << "accuracy: " << acc << "\n";
}
```

#### Benchmark — Logistic Regression (`bank.csv`)

**Dataset:** `datasets/bank.csv` (32,951 train / 8,237 test, 47 features after dropping 6 macro/day cols + label-encoding `loan`/`housing`/`default`/`y` + one-hot-encoding `job`/`marital`/`education`/`contact`/`month`/`poutcome`; `C = 1.0`, `lbfgs`, `tol = 1e-4`, `max_iter = 100`, median of 5 runs, `-O3 -DUSE_BLAS`)

- **Ubuntu (`ubuntu26`):** `Mon 2026-12-28 08:59:36 UTC` — `Linux 7.0.0-1024-azure (x86_64) | INTEL(R) XEON(R) PLATINUM 8573C (4 cores) | GitHub Actions: ubuntu26 (20261214.36.1)`

```text
Stage            Implementation                     Time    vs C++  Notes
--------------------------------------------------------------------------------------------
train            C++ Logistic (L-BFGS)          38.50 ms     1.00x  max_iter=100
train            sklearn LogisticReg           162.80 ms     4.23x  max_iter=100

predict (test)   C++ Logistic::predict           0.19 ms     1.00x
predict (test)   sklearn predict                 0.62 ms     3.27x
```

Shared-split classification metrics (80/20 split, identical rows):

```text
Model                       Accuracy  Precision     Recall         F1    LogLoss
------------------------------------------------------------------------------
C++ Logistic (L-BFGS)         0.9066     0.6439     0.3773     0.4758     0.2390
sklearn LogisticReg           0.9065     0.6433     0.3762     0.4748     0.2390
```

- **Apple Silicon (M4):** `Mon 2026-12-28 14:19:57 IST` — `Darwin 27.0.0 (arm64) | Apple M4 (10 cores) | local`

```text
Stage            Implementation                     Time    vs C++  Notes
--------------------------------------------------------------------------------------------
train            C++ Logistic (L-BFGS)           9.48 ms     1.00x  max_iter=100
train            sklearn LogisticReg             9.12 ms     0.96x  max_iter=100

predict (test)   C++ Logistic::predict           0.07 ms     1.00x
predict (test)   sklearn predict                 0.15 ms     2.02x
```

Shared-split classification metrics (80/20 split, identical rows):

```text
Model                       Accuracy  Precision     Recall         F1    LogLoss
------------------------------------------------------------------------------
C++ Logistic (L-BFGS)         0.9057     0.6828     0.3417     0.4555     0.2310
sklearn LogisticReg           0.9055     0.6829     0.3396     0.4537     0.2309
```

---

### `src/Classification.h` — `Classification`

Includes: `<cmath>`, `<cstddef>`, `<stdexcept>`, `<string>`, `<vector>`.

Binary classification metrics built from the confusion matrix (`tp`, `tn`, `fp`, `fn`).

| Method | Signature | Description | Edge Cases / Throws |
|---|---|---|---|
| `Classification` | `Classification(const std::vector<double>& y_true, const std::vector<double>& y_pred)` | Computes confusion counts via `calculate()` | size mismatch or non-`{0, 1}` → `std::invalid_argument` |
| `calculate` | `void calculate(const std::vector<double>& y_true, const std::vector<double>& y_pred)` | Resets counts and recomputes `tp`/`tn`/`fp`/`fn` | size mismatch or non-`{0, 1}` → `std::invalid_argument` |
| `accuracy` | `double accuracy() const` | $(TP + TN) / (TP + TN + FP + FN)$ | returns `0.0` if empty |
| `precision` | `double precision() const` | $TP / (TP + FP)$ | returns `0.0` if `TP + FP == 0` |
| `recall` | `double recall() const` | $TP / (TP + FN)$ | returns `0.0` if `TP + FN == 0` |
| `f1_score` | `double f1_score() const` | $2 \cdot \frac{P \cdot R}{P + R}$ | returns `0.0` if `P + R == 0` |
| `scores` | `std::vector<double> scores() const` | `{accuracy, precision, recall, f1_score}` | safe on empty |

---

### `src/Matrix.h` — `Matrix<T>` (commented out)

The entire file is commented out and not included anywhere. It contains a stub:

```cpp
// T multiply(std::vector<T>& a, std::vector<T>& b);
// dot product sum a_i * b_i; throws std::runtime_error("Matrix Size Mismatch") if sizes differ.
```

It is reserved for future linear-algebra work and is not part of the public API.

---

## Complete End-to-End Example

This is the canonical pipeline (also used in `lin.cpp`), loading housing data, splitting, scaling, training with gradient descent, and evaluating:

```cpp
#include <cmath>
#include <iostream>
#include <memory>
#include "src/csv_reader.h"
#include "src/Table.h"
#include "src/Linear.h"
#include "src/Stats.h"

int main() {
  // 1. Load CSV, dropping the text column
  std::unique_ptr<Table> data(CSVReader::read_csv("datasets/housing.csv", {"ocean_proximity"}));
  // data: 20,433 rows x 9 columns, all numeric

  // 2. Split into train/test (80/20, seed 255)
  Table train, test;
  data->test_train_split(&train, &test, 0.2);

  // 3. Split off the target column (last column = median_house_value)
  auto y_train = train.split(static_cast<int>(train.colsize()) - 1);
  auto y_test  = test.split(static_cast<int>(test.colsize()) - 1);

  // 4. Scale features: compute stats on train, apply to test (no leakage)
  auto scaler = train.scale();
  test.apply_scale(scaler);

  // 5. Train linear regression with batch gradient descent
  Linear model(&train, y_train);
  model.optimise(&train, y_train, 10000);   // prints progress bar

  // 6. Evaluate with RMSE
  auto y_pred = model.predict(&test);
  double rmse = Stats<double>::rmse(y_pred, y_test);
  std::cout << "test RMSE: $" << rmse << "\n";
}
```

Compile and run:
```bash
g++ -std=c++17 -Wall -Wextra -O3 example.cpp -o example && ./example
```

---

## Known Limits & Design Notes

1. **Always scale `test` with `train`'s scaler.** Calling `model.predict(&test)` on unscaled test data causes predictions to explode (measured ~$97.5M RMSE on `housing.csv` vs $70,902 when properly scaled). Always call `test.apply_scale(scaler)` where `scaler = train.scale()`.

2. **No `min_max_scale()` stat persistence.** Unlike `scale()`, `min_max_scale()` does not return `{min, max}` pairs for transforming a separate test set.

3. **Mixed-column type detection.** `scale()`, `apply_scale()`, and `min_max_scale()` inspect only row 0 to check whether a column is numeric. If a later row contains a `std::string`, `num(r, c)` throws with the exact `r` and `c`.

4. **Target `y` is not scaled.** For MSE linear regression, scaling only `X` is sufficient for fast, stable gradient descent and keeps costs and predictions directly in real price units.

5. **Memory overhead of mixed-type cells.** Column-major storage keeps numeric columns as plain contiguous `std::vector<double>` (no per-cell variant overhead). `Linear::optimise` additionally flattens features once into a contiguous `std::vector<double>` so the hot loop pays zero variant-unpacking cost.

6. **Global RNG reset.** `Table::test_train_split` calls `std::srand(255)` on every invocation, producing deterministic splits while also resetting the global C RNG state.

7. **Unused code.** `Stats`'s two 2D scaling overloads and `src/Matrix.h` are currently unused (reserved for future work).

8. **CSV assumptions.** `CSVReader::read_csv` expects unquoted fields in a seekable regular file, skips rows containing blank cells instead of imputing them, and lets `std::strtod` parse literal `"nan"`/`"inf"`. Quoted fields with embedded commas/newlines are not supported; `tellg()` assumes a seekable file (not a pipe or stdin).

9. **Fixed learning rate.** `Linear` uses a fixed `lr = 0.01`. Features must be scaled (`train.scale()`) before `optimise()`, or gradient descent will diverge to `NaN`/`inf`. `Logistic` uses L-BFGS with line search and is less sensitive to scaling, though scaling is still recommended.
