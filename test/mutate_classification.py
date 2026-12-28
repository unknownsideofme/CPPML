#!/usr/bin/env python3
"""Mutation tester for src/Classification.h."""
import sys

CLASSIFICATION_SUITE = (
    "src/Classification.h",
    "test/test_classification.cpp",
    [
        ("acc_int_division",
         "static_cast<double>(tp + tn) / total",
         "(tp + tn) / total"),
        ("prec_uses_fn_instead_of_fp",
         "int denom = tp + fp;",
         "int denom = tp + fn;"),
        ("rec_uses_fp_instead_of_fn",
         "int denom = tp + fn;",
         "int denom = tp + fp;"),
        ("f1_drops_factor_2",
         "2.0 * (p * r) / (p + r)",
         "(p * r) / (p + r)"),
        ("acc_skips_zero_guard",
         "return total == 0 ? 0.0 : static_cast<double>(tp + tn) / total;",
         "return static_cast<double>(tp + tn) / total;"),
        ("calc_skips_reset",
         "tp = tn = fp = fn = 0;",
         ""),
        ("calc_skips_size_check",
         'if (y_true.size() != y_pred.size())\n            throw std::invalid_argument("prediction/label size mismatch");',
         ""),
        ("calc_skips_binary_check",
         'throw std::invalid_argument("labels must be 0 or 1 at i=" + std::to_string(i));',
         ""),
    ],
)

if __name__ == "__main__":
    from mutate_all import run_suite

    killed, tested = run_suite("classification", *CLASSIFICATION_SUITE)
    sys.exit(0 if tested and killed == tested else 1)
