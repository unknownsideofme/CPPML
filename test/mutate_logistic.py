#!/usr/bin/env python3
"""Mutation tester for src/Logistic.h."""
import sys

LOGISTIC_SUITE = (
    "src/Logistic.h",
    "test/test_logistic.cpp",
    [
        ("sigmoid_neg_branch_wrong",
         "    return e / (1.0 + e);",
         "    return 1.0 / (1.0 + e);"),
        ("predict_proba_drops_bias",
         "std::vector<double> res(m, w[0]);",
         "std::vector<double> res(m, 0.0);"),
        ("cost_skips_binary_check",
         "    check_binary_labels(y);\n    constexpr double eps = 1e-15;",
         "    constexpr double eps = 1e-15;"),
        ("cost_skips_nan_check",
         '      if (!std::isfinite(h[i]))\n        throw std::invalid_argument("non-finite probability at i=" + std::to_string(i));',
         ""),
        ("cost_skips_clamp",
         "      double p = std::clamp(h[i], eps, 1.0 - eps);",
         "      double p = h[i];"),
        ("gradient_wrong_sign",
         "err[i] = h[i] - y[i];",
         "err[i] = y[i] - h[i];"),
        ("loss_reg_penalizes_bias",
         "for (size_t j = 1; j <= n; j++) {",
         "for (size_t j = 0; j <= n; j++) {"),
        ("loss_skips_reg_grad",
         "if (need_grad) grad[j] += lambda * weights[j];",
         ""),
        ("grad_inf_skips_nan_check",
         '      if (!std::isfinite(v))\n        throw std::runtime_error("non-finite gradient in train()");',
         ""),
        ("lbfgs_skips_forward_loop",
         "for (size_t j = 0; j < d; j++) r[j] += s_hist[idx][j] * coeff;",
         ""),
        ("lbfgs_drops_gamma_scale",
         "if (yy_last > 0.0) gamma = sy_last / yy_last;",
         ""),
        ("lbfgs_wrong_dir_sign",
         "for (size_t j = 0; j < d; j++) dir[j] = -r[j];",
         "for (size_t j = 0; j < d; j++) dir[j] = r[j];"),
        ("lbfgs_ring_drops_wrap",
         "      for (size_t i = count; i-- > 0;) {\n        size_t idx = (head + i) % m_hist;",
         "      for (size_t i = count; i-- > 0;) {\n        size_t idx = head + i;"),
    ],
)

if __name__ == "__main__":
    from mutate_all import run_suite

    killed, tested = run_suite("logistic", *LOGISTIC_SUITE)
    sys.exit(0 if tested and killed == tested else 1)
