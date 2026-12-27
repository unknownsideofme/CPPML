#pragma once
#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include "Table.h"
#include <lapacke.h>
class Linear {
private:
  size_t n;
  std::vector<double> w;
  double lr;

public:
  Linear(Table *x, const std::vector<double> &y) {
    if (x->rowsize() != y.size()) throw std::invalid_argument("row/label mismatch");
    this->n = x->colsize();
    w = std::vector<double>(n + 1, 0.0);
    lr = 0.01;
  }
  std::vector<double> predict(Table *x) {
    if (x->colsize() != n) throw std::invalid_argument("feature count mismatch");
    std::vector<double> res(x->rowsize());
    for (size_t j = 0; j < x->rowsize(); j++) {
      double ans = w[0];
      for (size_t i = 0; i < n; i++) {
        ans += w[i + 1] * x->num(j, i);
      }
      res[j] = ans;
    }
    return res;
  }
  double cost(const std::vector<double> &h, const std::vector<double> &y) {
    size_t m = h.size();
    if (m == 0 || m != y.size()) throw std::invalid_argument("row/label mismatch");
    double total = 0;
    for (size_t i = 0; i < m; i++) {
      double err = h[i] - y[i];
      total += err * err;
    }
    return total / (2.0 * m);
  }
  std::vector<double> gradient(Table *x, const std::vector<double> &h, const std::vector<double> &y) {
    size_t m = h.size();
    if (m == 0 || m != y.size() || x->rowsize() != m || x->colsize() != n)
      throw std::invalid_argument("invalid dimensions");
    std::vector<double> grad(n + 1, 0.0);
    for (size_t i = 0; i < m; i++) {
      double err = h[i] - y[i];
      grad[0] += err;
      for (size_t j = 0; j < n; j++) {
        grad[j + 1] += err * x->num(i, j);
      }
    }
    for (double &g : grad) g /= m;
    return grad;
  }
  void optimise(Table *x, const std::vector<double> &y, int epochs) {
    size_t m = x->rowsize();
    if (m == 0 || m != y.size() || x->colsize() != n)
      throw std::invalid_argument("invalid dimensions");

    // Flatten once so every epoch reads contiguous memory with zero heap allocations.
    std::vector<double> flat(m * n);
    for (size_t row = 0; row < m; row++)
      for (size_t i = 0; i < n; i++)
        flat[row * n + i] = x->num(row, i);

    std::vector<double> grad(n + 1);
    double inv_m = 1.0 / m;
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
      double j = total / (2.0 * m);
      if (j < best_cost) {
        best_cost = j;
        best_w = w;
      }
      for (size_t i = 0; i <= n; i++) {
        w[i] -= lr * (grad[i] * inv_m);
      }
      int pct = static_cast<int>(100LL * (ep + 1) / epochs);
      if (pct != last_pct) {
        int filled = static_cast<int>(static_cast<long long>(bar_width) * (ep + 1) / epochs);
        std::cout << "\r[" << std::string(filled, '=')
                  << std::string(bar_width - filled, ' ') << "] " << pct << "%" << std::flush;
        last_pct = pct;
      }
    }
    if (epochs > 0) std::cout << "\n";
    w = best_w;
  }

  void train(Table *x, const std::vector<double> &y) {
    size_t rows = x->rowsize();
    if (rows == 0 || rows != y.size() || x->colsize() != n)
      throw std::invalid_argument("invalid dimensions");

    int m = static_cast<int>(rows);
    int cols = static_cast<int>(n) + 1; // +1 for bias column of 1.0s
    std::vector<double> flat(rows * static_cast<size_t>(cols));
    for (size_t i = 0; i < rows; i++) {
      flat[i * cols] = 1.0;
      for (size_t j = 0; j < n; j++)
        flat[i * cols + j + 1] = x->num(i, j);
    }

    // Copy y because LAPACKE_dgels overwrites rhs in place.
    std::vector<double> rhs = y;
    if (static_cast<int>(rhs.size()) < cols) rhs.resize(cols, 0.0);

    int err = LAPACKE_dgels(LAPACK_ROW_MAJOR, 'N', m, cols, 1,
                            flat.data(), cols, rhs.data(), 1);
    if (err != 0)
      throw std::runtime_error("LAPACKE_dgels failed with info=" + std::to_string(err));

    w.assign(rhs.begin(), rhs.begin() + cols);
  }
  
};