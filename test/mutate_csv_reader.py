#!/usr/bin/env python3
"""Minimal mutation tester for src/csv_reader.h.

Copies src/ and test/test_csv_reader.cpp into a temp directory (never touches
real source files), injects one bug at a time, compiles with sanitizers, and
checks that the test binary fails (kills the mutant).
"""
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent

MUTANTS = [
    ("skip_header_disabled",
     "cur = (line_end < end) ? line_end + 1 : end;",
     "cur = cur;"),
    ("header_crlf_strip_disabled",
     "const char* content_end = (line_end > cur && *(line_end - 1) == '\\r') ? line_end - 1 : line_end;",
     "const char* content_end = line_end;"),
    ("data_crlf_strip_disabled",
     "            content_end = (line_end > cur && *(line_end - 1) == '\\r') ? line_end - 1 : line_end;",
     "            content_end = line_end;"),
    ("blank_line_skip_disabled",
     "if (cur == content_end) { cur = next; continue; }",
     "if (false) { cur = next; continue; }"),
    ("blank_cell_skip_disabled",
     "if (first_non_ws == cell_end) { skip_row = true; break; }",
     "if (false) { skip_row = true; break; }"),
    ("whitespace_cell_skip_disabled",
     "while (first_non_ws < cell_end && (*first_non_ws == ' ' || *first_non_ws == '\\t'))",
     "while (false)"),
    ("drop_cols_inverted",
     "std::find(drop_cols.begin(), drop_cols.end(), name) != drop_cols.end()",
     "std::find(drop_cols.begin(), drop_cols.end(), name) == drop_cols.end()"),
    ("trailing_garbage_allowed",
     "if (parse_end == p || parse_end != cell_end)",
     "if (parse_end == p)"),
    ("trailing_space_trim_disabled",
     "(*parse_end == ' ' || *parse_end == '\\t')",
     "false"),
    ("col_count_check_disabled",
     "if (!data->isEmpty() && row.size() != data->colsize())",
     "if (false)"),
    ("corrupt_numeric_value",
     "row.emplace_back(val);",
     "row.emplace_back(0.0);"),
    ("corrupt_string_value",
     "row.emplace_back(std::string(p, cell_end - p));",
     "row.emplace_back(std::string());"),
]

def run_tests(test_cpp: pathlib.Path, bin_path: pathlib.Path) -> str:
    comp = subprocess.run(
        ["g++", "-std=c++17", "-Wall", "-Wextra", "-g",
         "-fsanitize=address,undefined", str(test_cpp), "-o", str(bin_path)],
        capture_output=True, text=True,
    )
    if comp.returncode != 0:
        return "COMPILE_FAIL"
    try:
        run = subprocess.run([str(bin_path)], cwd=ROOT, capture_output=True, text=True, timeout=5)
    except subprocess.TimeoutExpired:
        return "KILLED"
    return "SURVIVED" if run.returncode == 0 else "KILLED"

def main() -> int:
    original = (ROOT / "src" / "csv_reader.h").read_text()
    killed = 0
    tested = 0
    with tempfile.TemporaryDirectory(prefix="cppml_mut_") as td:
        tmp = pathlib.Path(td)
        shutil.copytree(ROOT / "src", tmp / "src")
        (tmp / "test").mkdir()
        test_cpp = tmp / "test" / "test_csv_reader.cpp"
        shutil.copy2(ROOT / "test" / "test_csv_reader.cpp", test_cpp)
        bin_path = tmp / "test_bin"

        baseline = run_tests(test_cpp, bin_path)
        if baseline != "SURVIVED":
            print(f"ABORT: baseline tests failed ({baseline})!")
            return 1

        mut_header = tmp / "src" / "csv_reader.h"
        for name, target, replacement in MUTANTS:
            matches = original.count(target)
            if matches != 1:
                print(f"[SKIP]         {name} (target matched {matches} times)")
                continue
            tested += 1
            mut_header.write_text(original.replace(target, replacement, 1))
            status = run_tests(test_cpp, bin_path)
            print(f"[{status:<12}] {name}")
            if status == "KILLED":
                killed += 1

    pct = (100.0 * killed / tested) if tested else 0.0
    print(f"\nMutation score: {killed}/{tested} ({pct:.0f}%)")
    return 0 if tested and killed == tested else 1

if __name__ == "__main__":
    sys.exit(main())
