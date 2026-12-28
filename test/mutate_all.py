#!/usr/bin/env python3
"""Mutation tester for src/Table.h, src/Stats.h, src/Linear.h, and src/csv_reader.h.

Usage:
  python3 test/mutate_all.py           # run all suites
  python3 test/mutate_all.py table     # run one suite: csv_reader | table | stats | linear

Copies src/ and test/ into a temp directory (never modifies real source files),
injects one bug at a time, compiles with ASan + UBSan, and verifies the test fails.
"""
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent

SUITES = {
    "csv_reader": (
        "src/csv_reader.h",
        "test/test_csv_reader.cpp",
        [
            ("skip_header_disabled",
             "cur = (line_end < end) ? line_end + 1 : end;",
             "cur = cur;"),
            ("data_crlf_strip_disabled",
             "      content_end =\n          (line_end > cur && *(line_end - 1) == '\\r') ? line_end - 1 : line_end;",
             "      content_end = line_end;"),
            ("blank_line_skip_disabled",
             "      if (cur == content_end) {\n        cur = next;\n        continue;\n      }",
             "      if (false) {\n        cur = next;\n        continue;\n      }"),
            ("blank_cell_skip_disabled",
             "if (first_non_ws == cell_end) {\n            skip_row = true;\n            break;\n          }",
             "if (false) {\n            skip_row = true;\n            break;\n          }"),
            ("whitespace_cell_skip_disabled",
             "while (first_non_ws < cell_end &&\n                 (*first_non_ws == ' ' || *first_non_ws == '\\t'))",
             "while (false)"),
            ("drop_cols_inverted",
             "std::find(drop_cols.begin(), drop_cols.end(), name) != drop_cols.end()",
             "std::find(drop_cols.begin(), drop_cols.end(), name) == drop_cols.end()"),
            ("fast_decimal_neg_dropped",
             "out = neg ? -val : val;",
             "out = val;"),
            ("fast_decimal_frac_dropped",
             "double val = static_cast<double>(mantissa) / POW10[frac_digits];",
             "double val = static_cast<double>(mantissa);"),
            ("trailing_garbage_allowed",
             "if (cur == cell_end) {",
             "if (true) {"),
            ("col_count_check_disabled",
             "if (has_rows && row_buf.size() != keep_cols)",
             "if (false)"),
            ("corrupt_numeric_value",
             "dcols[j].push_back(pc.dval);",
             "dcols[j].push_back(0.0);"),
            ("corrupt_string_value",
             "scols[j].emplace_back(pc.ptr, pc.len);",
             "scols[j].emplace_back();"),
        ],
    ),
    "table": (
        "src/Table.h",
        "test/test_table.cpp",
        [
            ("num_omits_coords",
             'throw std::runtime_error("non-numeric cell at r=" + std::to_string(r) +\n                             ", c=" + std::to_string(c));',
             'throw std::runtime_error("non-numeric cell");'),
            ("colmax_uses_min",
             "    const auto &col = num_col(static_cast<size_t>(idx));\n    double ans = col[l];\n    for (size_t i = l + 1; i <= r; i++) ans = std::max(ans, col[i]);",
             "    const auto &col = num_col(static_cast<size_t>(idx));\n    double ans = col[l];\n    for (size_t i = l + 1; i <= r; i++) ans = std::min(ans, col[i]);"),
            ("colmin_uses_max",
             "    const auto &col = num_col(static_cast<size_t>(idx));\n    double ans = col[l];\n    for (size_t i = l + 1; i <= r; i++) ans = std::min(ans, col[i]);",
             "    const auto &col = num_col(static_cast<size_t>(idx));\n    double ans = col[l];\n    for (size_t i = l + 1; i <= r; i++) ans = std::max(ans, col[i]);"),
            ("colmean_off_by_one",
             "    return ans / (r - l + 1);\n  }\n\n  double rowmax",
             "    return ans / (r - l);\n  }\n\n  double rowmax"),
            ("split_skips_erase",
             "cols.erase(cols.begin() + static_cast<ptrdiff_t>(c));",
             ";"),
            ("apply_scale_ignores_zero_sd",
             "      if (sd == 0.0) {\n        std::fill(col.begin(), col.end(), 0.0);\n      } else {",
             "      if (false) {\n        std::fill(col.begin(), col.end(), 0.0);\n      } else {"),
            ("apply_scale_skips_width_check",
             'if (stats.size() != n) throw std::invalid_argument("scaler column mismatch");',
             ""),
            ("split_allows_test_eq_this",
             "if (test == this || test == train)",
             "if (test == train)"),
            ("split_allows_test_eq_train",
             "if (test == this || test == train)",
             "if (test == this)"),
            ("split_allows_bad_ratio",
             "if (ratio < 0.0 || ratio > 1.0)",
             "if (false)"),
            ("split_unseeded_rand",
             "std::srand(255);",
             ""),
            ("flatten_col_major_wrong_stride",
             "std::copy_n(col.data(), m, ans.data() + j * m);",
             "std::copy_n(col.data(), m, ans.data() + j);"),
            ("tail_starts_at_zero",
             "print_rows(n < m ? m - n : 0, m);",
             "print_rows(0, m);"),
        ],
    ),
    "stats": (
        "src/Stats.h",
        "test/test_stats.cpp",
        [
            ("mean_wrong_divisor",
             "T mean = sum / T(vec.size()) ;",
             "T mean = sum / T(vec.size() + 1) ;"),
            ("variance_sample_instead_of_pop",
             "T var = sum / T(vec.size()) ;",
             "T var = sum / T(vec.size() - 1) ;"),
            ("std_dev_skips_sqrt",
             "T deviation = sqrt( Stats::variance( vec )) ;",
             "T deviation = Stats::variance( vec ) ;"),
            ("mm1d_zero_range_div",
             "vec[i] = (range == T(0)) ? T(0) : (vec[i] - min_val) / range ;",
             "vec[i] = (vec[i] - min_val) / range ;"),
            ("mm2d_zero_range_div",
             "vec[i][col] = (range == T(0)) ? T(0) : (vec[i][col] - min_val) / range;",
             "vec[i][col] = (vec[i][col] - min_val) / range;"),
            ("mm2d_bounds_disabled",
             'if (col >= vec[0].size()) throw std::out_of_range("Index out of bounds");',
             ""),
            ("std1d_zero_sd_div",
             "vec[i] = (sd == T(0)) ? T(0) : (vec[i] - m) / sd;",
             "vec[i] = (vec[i] - m) / sd;"),
            ("std2d_zero_sd_div",
             "vec[i][col] = (sd == T(0)) ? T(0) : (vec[i][col] - mean_val) / sd;",
             "vec[i][col] = (vec[i][col] - mean_val) / sd;"),
            ("std2d_bounds_disabled",
             'if (col >= vec[0].size() || col < 0 ) throw std::out_of_range("Index out of bounds");',
             ""),
            ("rmse_returns_mse",
             "return std::sqrt(sum / T(y_pred.size())); // computes RMSE, not MSE",
             "return sum / T(y_pred.size());"),
            ("rmse_skips_size_check",
             "if (y_pred.empty() || y_pred.size() != y_true.size())",
             "if (false)"),
        ],
    ),
    "linear": (
        "src/Linear.h",
        "test/test_linear.cpp",
        [
            ("predict_drops_bias",
             "std::vector<double> res(m, w[0]);",
             "std::vector<double> res(m, 0.0);"),
            ("predict_skips_feature_check",
             'if (x->colsize() != n) throw std::invalid_argument("feature count mismatch");',
             ""),
            ("cost_missing_factor_2",
             "return total / (2.0 * m);",
             "return total / m;"),
            ("gradient_drops_bias",
             "grad[0] = g0 / static_cast<double>(m);",
             "grad[0] = 0.0;"),
            ("gradient_wrong_sign",
             "err[i] = h[i] - y[i];",
             "err[i] = y[i] - h[i];"),
            ("gradient_skips_avg",
             "grad[j + 1] = gj / static_cast<double>(m);",
             "grad[j + 1] = gj;"),
            ("optimise_drops_bias_grad",
             "grad[0] += err;",
             ""),
            ("optimise_wrong_step_sign",
             "w[i] -= lr * (grad[i] * inv_m);",
             "w[i] += lr * (grad[i] * inv_m);"),
            ("optimise_skips_best_restore",
             "w = best_w;",
             ""),
            ("optimise_skips_zero_epoch_newline",
             'if (epochs > 0) std::cout << "\\n";',
             'std::cout << "\\n";'),
            ("train_drops_bias_col",
             "std::fill_n(A.data(), rows, 1.0);",
             "std::fill_n(A.data(), rows, 0.0);"),
            ("train_skips_rhs_resize",
             "if (rhs.size() < ldb) rhs.resize(ldb, 0.0);",
             ""),
            ("train_skips_weight_save",
             "w.assign(rhs.begin(), rhs.begin() + static_cast<ptrdiff_t>(cols));",
             ""),
            ("train_skips_dim_check",
             'if (rows == 0 || rows != y.size() || x->colsize() != n)\n      throw std::invalid_argument("invalid dimensions");',
             ""),
            ("train_wrong_col_offset",
             "std::copy_n(col.data(), rows, A.data() + (j + 1) * rows);",
             "std::copy_n(col.data(), rows, A.data() + j * rows);"),
        ],
    ),
}

def lapack_flags() -> list[str]:
    if sys.platform == "darwin":
        return ["-DACCELERATE_NEW_LAPACK", "-framework", "Accelerate"]
    return ["-llapacke", "-llapack", "-lblas"]

def run_tests(test_cpp: pathlib.Path, bin_path: pathlib.Path, extra_flags: list[str] = ()) -> str:
    comp = subprocess.run(
        ["g++", "-std=c++17", "-Wall", "-Wextra", "-g",
         "-fsanitize=address,undefined", str(test_cpp), *extra_flags, "-o", str(bin_path)],
        capture_output=True, text=True,
    )
    if comp.returncode != 0:
        return "COMPILE_FAIL"
    try:
        run = subprocess.run([str(bin_path)], cwd=ROOT, capture_output=True, text=True, timeout=15)
    except subprocess.TimeoutExpired:
        return "KILLED"
    return "SURVIVED" if run.returncode == 0 else "KILLED"

def run_suite(name: str, header_rel: str, test_rel: str, mutants: list) -> tuple[int, int]:
    print(f"=== {name} ({header_rel}) ===")
    original = (ROOT / header_rel).read_text()
    killed = 0
    tested = 0
    with tempfile.TemporaryDirectory(prefix=f"cppml_mut_{name}_") as td:
        tmp = pathlib.Path(td)
        shutil.copytree(ROOT / "src", tmp / "src")
        (tmp / "test").mkdir()
        shutil.copy2(ROOT / "test" / "test_helpers.h", tmp / "test" / "test_helpers.h")
        test_cpp = tmp / test_rel
        shutil.copy2(ROOT / test_rel, test_cpp)
        bin_path = tmp / "test_bin"

        extra = lapack_flags() if name == "linear" else []
        baseline = run_tests(test_cpp, bin_path, extra)
        if baseline != "SURVIVED":
            print(f"ABORT: baseline {name} failed ({baseline})!")
            return 0, len(mutants)

        mut_header = tmp / header_rel
        for mname, target, replacement in mutants:
            matches = original.count(target)
            if matches != 1:
                print(f"[SKIP]         {mname} (target matched {matches} times)")
                continue
            tested += 1
            mut_header.write_text(original.replace(target, replacement, 1))
            status = run_tests(test_cpp, bin_path, extra)
            print(f"[{status:<12}] {mname}")
            if status == "KILLED":
                killed += 1

    pct = (100.0 * killed / tested) if tested else 0.0
    print(f"{name} score: {killed}/{tested} ({pct:.0f}%)\n")
    return killed, tested

def main() -> int:
    selected = sys.argv[1:] or list(SUITES.keys())
    unknown = [s for s in selected if s not in SUITES]
    if unknown:
        print(f"Unknown suite(s): {unknown}. Choose from: {list(SUITES.keys())}")
        return 1

    total_killed = 0
    total_tested = 0
    for name in selected:
        k, t = run_suite(name, *SUITES[name])
        total_killed += k
        total_tested += t

    pct = (100.0 * total_killed / total_tested) if total_tested else 0.0
    print(f"TOTAL mutation score: {total_killed}/{total_tested} ({pct:.0f}%)")
    return 0 if total_tested and total_killed == total_tested else 1

if __name__ == "__main__":
    sys.exit(main())
