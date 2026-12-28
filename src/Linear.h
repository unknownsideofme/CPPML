#pragma once
#include "Table.h"
#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __APPLE__
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#elif defined(USE_MKL)
#include <mkl_lapacke.h> // Intel oneMKL (x86_64): compile with -DUSE_MKL -lmkl_rt
#else
#include <lapacke.h>     // Linux Intel/AMD (OpenBLAS / reference LAPACKE)
#endif

class Linear {
private:
  size_t n;
  std::vector<double> w;
  double lr;

public:
  Linear(Table *x, const std::vector<double> &y) {
    if (!x) throw std::invalid_argument("null table pointer");
    if (x->rowsize() != y.size()) throw std::invalid_argument("row/label mismatch");
    this->n = x->colsize();
    w = std::vector<double>(n + 1, 0.0);
    lr = 0.01;
  }

  // Column-major SIMD-friendly prediction: outer loop over features, inner over rows.
  std::vector<double> predict(Table *x) {
    if (!x) throw std::invalid_argument("null table pointer");
    if (x->colsize() != n) throw std::invalid_argument("feature count mismatch");
    size_t m = x->rowsize();
    std::vector<double> res(m, w[0]);
    for (size_t j = 0; j < n; j++) {
      const auto &col = x->num_col(j);
      double wj = w[j + 1];
      for (size_t i = 0; i < m; i++) res[i] += wj * col[i];
    }
    return res;
  }

  double cost(const std::vector<double> &h, const std::vector<double> &y) {
    size_t m = h.size();
    if (m == 0 || m != y.size()) throw std::invalid_argument("row/label mismatch");
    double total = 0.0;
    for (size_t i = 0; i < m; i++) {
      double err = h[i] - y[i];
      total += err * err;
    }
    return total / (2.0 * m);
  }

  std::vector<double> gradient(Table *x, const std::vector<double> &h,
                               const std::vector<double> &y) {
    size_t m = h.size();
    if (!x || m == 0 || m != y.size() || x->rowsize() != m || x->colsize() != n)
      throw std::invalid_argument("invalid dimensions");
    std::vector<double> grad(n + 1, 0.0);
    std::vector<double> err(m);
    double g0 = 0.0;
    for (size_t i = 0; i < m; i++) {
      err[i] = h[i] - y[i];
      g0 += err[i];
    }
    grad[0] = g0 / static_cast<double>(m);
    for (size_t j = 0; j < n; j++) {
      const auto &col = x->num_col(j);
      double gj = 0.0;
      for (size_t i = 0; i < m; i++) gj += err[i] * col[i];
      grad[j + 1] = gj / static_cast<double>(m);
    }
    return grad;
  }

  void optimise(Table *x, const std::vector<double> &y, int epochs) {
    if (!x) throw std::invalid_argument("null table pointer");
    if (epochs < 0) throw std::invalid_argument("epochs must be >= 0");
    size_t m = x->rowsize();
    if (m == 0 || m != y.size() || x->colsize() != n)
      throw std::invalid_argument("invalid dimensions");

    // Flatten once to row-major so each row's pred, err, and grad stay in registers (1 pass/epoch).
    std::vector<double> flat(m * n);
    for (size_t j = 0; j < n; j++) {
      const auto &col = x->num_col(j);
      for (size_t i = 0; i < m; i++) flat[i * n + j] = col[i];
    }

    std::vector<double> grad(n + 1);
    double inv_m = 1.0 / static_cast<double>(m);
    double best_cost = std::numeric_limits<double>::infinity();
    std::vector<double> best_w = w;
    constexpr int bar_width = 30;
    int last_pct = -1;
    for (int ep = 0; ep < epochs; ep++) {
      double total = 0.0;
      std::fill(grad.begin(), grad.end(), 0.0);
      for (size_t row = 0; row < m; row++) {
        const double *xr = &flat[row * n];
        double pred = w[0];
        for (size_t i = 0; i < n; i++) pred += w[i + 1] * xr[i];
        double err = pred - y[row];
        total += err * err;
        grad[0] += err;
        for (size_t i = 0; i < n; i++) grad[i + 1] += err * xr[i];
      }
      double cur_cost = total / (2.0 * m);
      if (cur_cost < best_cost) {
        best_cost = cur_cost;
        best_w = w;
      }
      for (size_t i = 0; i <= n; i++) w[i] -= lr * (grad[i] * inv_m);

      int pct = static_cast<int>(100LL * (ep + 1) / epochs);
      if (pct != last_pct) {
        int filled =
            static_cast<int>(static_cast<long long>(bar_width) * (ep + 1) / epochs);
        std::cout << "\r[" << std::string(static_cast<size_t>(filled), '=')
                  << std::string(static_cast<size_t>(bar_width - filled), ' ')
                  << "] " << pct << "%" << std::flush;
        last_pct = pct;
      }
    }
    if (epochs > 0) std::cout << "\n";
    w = best_w;
  }

  // Closed-form OLS via column-major QR (zero row->col transpose overhead).
  void train(Table *x, const std::vector<double> &y) {
    if (!x) throw std::invalid_argument("null table pointer");
    size_t rows = x->rowsize();
    if (rows == 0 || rows != y.size() || x->colsize() != n)
      throw std::invalid_argument("invalid dimensions");

    size_t cols = n + 1; // +1 for bias column of 1.0s
    std::vector<double> A(rows * cols);
    std::fill_n(A.data(), rows, 1.0);
    for (size_t j = 0; j < n; j++) {
      const auto &col = x->num_col(j);
      std::copy_n(col.data(), rows, A.data() + (j + 1) * rows);
    }

    // Copy y because LAPACK overwrites rhs in place.
    size_t ldb = std::max(rows, cols);
    std::vector<double> rhs = y;
    if (rhs.size() < ldb) rhs.resize(ldb, 0.0);

#ifdef __APPLE__
    char trans = 'N';
    __LAPACK_int m = static_cast<__LAPACK_int>(rows);
    __LAPACK_int ncols = static_cast<__LAPACK_int>(cols);
    __LAPACK_int nrhs = 1;
    __LAPACK_int lda = m;
    __LAPACK_int ldb_i = static_cast<__LAPACK_int>(ldb);
    __LAPACK_int lwork = -1;
    __LAPACK_int info = 0;
    double wkopt = 0.0;
    dgels_(&trans, &m, &ncols, &nrhs, A.data(), &lda, rhs.data(), &ldb_i,
           &wkopt, &lwork, &info);
    if (info != 0)
      throw std::runtime_error("dgels_ workspace query failed with info=" +
                               std::to_string(info));
    lwork = static_cast<__LAPACK_int>(wkopt);
    std::vector<double> work(static_cast<size_t>(lwork));
    dgels_(&trans, &m, &ncols, &nrhs, A.data(), &lda, rhs.data(), &ldb_i,
           work.data(), &lwork, &info);
    int err = static_cast<int>(info);
#else
    int err = LAPACKE_dgels(LAPACK_COL_MAJOR, 'N', static_cast<int>(rows),
                            static_cast<int>(cols), 1, A.data(),
                            static_cast<int>(rows), rhs.data(),
                            static_cast<int>(ldb));
#endif
    if (err != 0)
      throw std::runtime_error("LAPACK dgels failed with info=" +
                               std::to_string(err));

    w.assign(rhs.begin(), rhs.begin() + static_cast<ptrdiff_t>(cols));
  }
};
