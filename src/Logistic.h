#pragma once
#include "Table.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef USE_BLAS
#ifdef __APPLE__
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#elif defined(USE_MKL)
#include <mkl_cblas.h>
#else
#include <cblas.h>
#endif
#endif

class Logistic {
private:
  size_t n;
  double lambda; // L2 penalty strength (lambda = 1 / C to match sklearn)
  std::vector<double> w;

  static void check_binary_labels(const std::vector<double> &y) {
    for (size_t i = 0; i < y.size(); i++) {
      if (y[i] != 0.0 && y[i] != 1.0)
        throw std::invalid_argument("label must be 0 or 1 at i=" + std::to_string(i));
    }
  }

  static double dot(const std::vector<double> &a, const std::vector<double> &b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); i++) s += a[i] * b[i];
    return s;
  }

  // Summed log-loss + (lambda/2)*||w[1..n]||^2 so lambda = 1/C matches sklearn.
  // Column-major 3-step pass: z = X*w, vectorized exp/log1p over z, grad = X^T*err.
  double loss_and_grad(const std::vector<const double *> &col_ptrs,
                       const std::vector<double> &col_major,
                       const std::vector<double> &y,
                       const std::vector<double> &weights,
                       std::vector<double> &z, std::vector<double> &err,
                       std::vector<double> &grad, bool need_grad = true) const {
    size_t m = y.size();
    std::fill(z.begin(), z.end(), weights[0]);
#ifdef USE_BLAS
    (void)col_ptrs;
    if (n > 0) {
      cblas_dgemv(CblasColMajor, CblasNoTrans, static_cast<int>(m),
                  static_cast<int>(n), 1.0, col_major.data(),
                  static_cast<int>(m), weights.data() + 1, 1, 1.0, z.data(), 1);
    }
#else
    (void)col_major;
    for (size_t j = 0; j < n; j++) {
      const double *col = col_ptrs[j];
      double wj = weights[j + 1];
      for (size_t i = 0; i < m; i++) z[i] += wj * col[i];
    }
#endif
    double total = 0.0;
    double g0 = 0.0;
    for (size_t i = 0; i < m; i++) {
      double zi = z[i];
      // Single exp() shared by overflow-safe log(1 + exp(z)) - y*z and sigmoid(z).
      double e = std::exp(-std::fabs(zi));
      total += std::log1p(e) + (zi > 0.0 ? zi : 0.0) - y[i] * zi;
      if (need_grad) {
        double sig = (zi >= 0.0) ? (1.0 / (1.0 + e)) : (e / (1.0 + e));
        double ei = sig - y[i];
        err[i] = ei;
        g0 += ei;
      }
    }
    if (need_grad) {
      grad[0] = g0;
#ifdef USE_BLAS
      if (n > 0) {
        cblas_dgemv(CblasColMajor, CblasTrans, static_cast<int>(m),
                    static_cast<int>(n), 1.0, col_major.data(),
                    static_cast<int>(m), err.data(), 1, 0.0, grad.data() + 1, 1);
      }
#else
      for (size_t j = 0; j < n; j++) {
        const double *col = col_ptrs[j];
        double gj = 0.0;
        for (size_t i = 0; i < m; i++) gj += err[i] * col[i];
        grad[j + 1] = gj;
      }
#endif
    }
    if (lambda > 0.0) {
      double reg = 0.0;
      for (size_t j = 1; j <= n; j++) {
        reg += weights[j] * weights[j];
        if (need_grad) grad[j] += lambda * weights[j];
      }
      total += 0.5 * lambda * reg;
    }
    return total;
  }

  static double grad_inf_norm(const std::vector<double> &g) {
    double g_inf = 0.0;
    for (double v : g) {
      if (!std::isfinite(v))
        throw std::runtime_error("non-finite gradient in train()");
      g_inf = std::max(g_inf, std::fabs(v));
    }
    return g_inf;
  }

public:
  Logistic(Table *x, const std::vector<double> &y, double lambda = 1.0)
      : lambda(lambda) {
    if (!x) throw std::invalid_argument("null table pointer");
    if (x->rowsize() != y.size()) throw std::invalid_argument("row/label mismatch");
    if (lambda < 0.0 || !std::isfinite(lambda))
      throw std::invalid_argument("lambda must be finite and >= 0");
    check_binary_labels(y);
    n = x->colsize();
    w.assign(n + 1, 0.0);
  }

  static double sigmoid(double z) {
    if (z >= 0.0) return 1.0 / (1.0 + std::exp(-z));
    double e = std::exp(z);
    return e / (1.0 + e);
  }

  const std::vector<double> &weights() const { return w; }

  // Column-major SIMD-friendly probability prediction.
  std::vector<double> predict_proba(Table *x) const {
    if (!x || x->colsize() != n) throw std::invalid_argument("feature count mismatch");
    size_t m = x->rowsize();
    std::vector<double> res(m, w[0]);
    for (size_t j = 0; j < n; j++) {
      const auto &col = x->num_col(j);
      double wj = w[j + 1];
      for (size_t i = 0; i < m; i++) res[i] += wj * col[i];
    }
    for (double &v : res) v = sigmoid(v);
    return res;
  }

  std::vector<double> predict(Table *x, double threshold = 0.5) const {
    auto proba = predict_proba(x);
    for (double &p : proba) p = (p >= threshold) ? 1.0 : 0.0;
    return proba;
  }

  // Mean binary cross-entropy for evaluation (matches sklearn.metrics.log_loss).
  double cost(const std::vector<double> &h, const std::vector<double> &y) const {
    size_t m = h.size();
    if (m == 0 || m != y.size()) throw std::invalid_argument("row/label mismatch");
    check_binary_labels(y);
    constexpr double eps = 1e-15;
    double total = 0.0;
    for (size_t i = 0; i < m; i++) {
      if (!std::isfinite(h[i]))
        throw std::invalid_argument("non-finite probability at i=" + std::to_string(i));
      double p = std::clamp(h[i], eps, 1.0 - eps);
      total -= y[i] * std::log(p) + (1.0 - y[i]) * std::log(1.0 - p);
    }
    return total / static_cast<double>(m);
  }

  // Unregularized data-only mean gradient (matching cost() and Linear.h; train() adds L2).
  std::vector<double> gradient(Table *x, const std::vector<double> &h,
                               const std::vector<double> &y) const {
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
    double inv_m = 1.0 / static_cast<double>(m);
    grad[0] = g0 * inv_m;
    for (size_t j = 0; j < n; j++) {
      const auto &col = x->num_col(j);
      double gj = 0.0;
      for (size_t i = 0; i < m; i++) gj += err[i] * col[i];
      grad[j + 1] = gj * inv_m;
    }
    return grad;
  }

  // Fits weights via L-BFGS (two-loop recursion + strong Wolfe line search).
  void train(Table *x, const std::vector<double> &y, int max_iter = 100,
             double tol = 1e-4, size_t m_hist = 10) {
    if (!x || x->rowsize() == 0 || x->rowsize() != y.size() || x->colsize() != n)
      throw std::invalid_argument("invalid dimensions");
    if (max_iter < 0 || tol < 0.0 || m_hist == 0)
      throw std::invalid_argument("invalid optimizer parameters");
    check_binary_labels(y);

    size_t m = x->rowsize();
    size_t d = n + 1;
    std::vector<const double *> col_ptrs(n);
    for (size_t j = 0; j < n; j++) col_ptrs[j] = x->num_col(j).data();
    std::vector<double> col_major;
#ifdef USE_BLAS
    col_major = x->flatten_col_major(); // pure memcpy per column, zero transpose
#endif
    std::vector<double> z(m), err(m);

    // Fixed ring buffer: index 0 is oldest, count - 1 is newest.
    std::vector<std::vector<double>> s_hist(m_hist, std::vector<double>(d));
    std::vector<std::vector<double>> y_hist(m_hist, std::vector<double>(d));
    std::vector<double> rho_hist(m_hist, 0.0);
    size_t head = 0, count = 0;

    std::vector<double> g(d), g_try(d), q(d), r(d), dir(d), w_try(d), s(d), yv(d);
    std::vector<double> alpha(m_hist);

    double f = loss_and_grad(col_ptrs, col_major, y, w, z, err, g);
    if (!std::isfinite(f))
      throw std::runtime_error("non-finite loss in train()");
    constexpr double c1 = 1e-4;
    constexpr double c2 = 0.9;
    double inv_m = 1.0 / static_cast<double>(m);

    auto eval_step = [&](double a, std::vector<double> &w_out, std::vector<double> &g_out) {
      for (size_t j = 0; j < d; j++) w_out[j] = w[j] + a * dir[j];
      return loss_and_grad(col_ptrs, col_major, y, w_out, z, err, g_out, true);
    };

    for (int iter = 0; iter < max_iter; iter++) {
      // Check mean gradient norm to match sklearn's tol scaling.
      if (grad_inf_norm(g) * inv_m < tol) break;

      // Two-loop recursion approximating dir = -H_k^{-1} * g.
      q = g;
      for (size_t i = count; i-- > 0;) {
        size_t idx = (head + i) % m_hist;
        alpha[i] = rho_hist[idx] * dot(s_hist[idx], q);
        for (size_t j = 0; j < d; j++) q[j] -= alpha[i] * y_hist[idx][j];
      }
      double gamma = 1.0;
      if (count > 0) {
        size_t last = (head + count - 1) % m_hist;
        double sy_last = dot(s_hist[last], y_hist[last]);
        double yy_last = dot(y_hist[last], y_hist[last]);
        if (yy_last > 0.0) gamma = sy_last / yy_last;
      }
      for (size_t j = 0; j < d; j++) r[j] = gamma * q[j];
      for (size_t i = 0; i < count; i++) {
        size_t idx = (head + i) % m_hist;
        double beta = rho_hist[idx] * dot(y_hist[idx], r);
        double coeff = alpha[i] - beta;
        for (size_t j = 0; j < d; j++) r[j] += s_hist[idx][j] * coeff;
      }
      for (size_t j = 0; j < d; j++) dir[j] = -r[j];

      double g_dot_dir = dot(g, dir);
      if (g_dot_dir >= 0.0) {
        // Fallback to steepest descent if numerical noise breaks descent.
        head = 0;
        count = 0;
        for (size_t j = 0; j < d; j++) dir[j] = -g[j];
        g_dot_dir = dot(g, dir);
      }

      // Strong Wolfe line search (Nocedal & Wright Alg. 3.5 + 3.6 with bisection zoom).
      auto zoom = [&](double a_lo, double f_lo, double a_hi, double &f_out) {
        for (int zi = 0; zi < 20; zi++) {
          double a = 0.5 * (a_lo + a_hi);
          double f_a = eval_step(a, w_try, g_try);
          if (!std::isfinite(f_a) || f_a > f + c1 * a * g_dot_dir || f_a >= f_lo) {
            a_hi = a;
          } else {
            double dphi_a = dot(g_try, dir);
            if (std::fabs(dphi_a) <= -c2 * g_dot_dir) {
              f_out = f_a;
              return true;
            }
            if (dphi_a * (a_hi - a_lo) >= 0.0) a_hi = a_lo;
            a_lo = a;
            f_lo = f_a;
          }
          if (std::fabs(a_hi - a_lo) <= 1e-14 * std::max(1.0, a_lo)) break;
        }
        if (f_lo < f) {
          f_out = eval_step(a_lo, w_try, g_try);
          return std::isfinite(f_out) && f_out < f;
        }
        return false;
      };

      double a_prev = 0.0, f_prev = f, a_curr = 1.0, f_try = f;
      constexpr double a_max = 64.0;
      bool accepted = false;
      for (int ls = 0; ls < 20; ls++) {
        f_try = eval_step(a_curr, w_try, g_try);
        if (!std::isfinite(f_try) || f_try > f + c1 * a_curr * g_dot_dir ||
            (ls > 0 && f_try >= f_prev)) {
          accepted = zoom(a_prev, f_prev, a_curr, f_try);
          break;
        }
        double dphi = dot(g_try, dir);
        if (std::fabs(dphi) <= -c2 * g_dot_dir) {
          accepted = true;
          break;
        }
        if (dphi >= 0.0) {
          accepted = zoom(a_curr, f_try, a_prev, f_try);
          break;
        }
        if (a_curr >= a_max) break;
        a_prev = a_curr;
        f_prev = f_try;
        a_curr = std::min(a_curr * 2.0, a_max);
      }
      if (!accepted) break;

      for (size_t j = 0; j < d; j++) {
        s[j] = w_try[j] - w[j];
        yv[j] = g_try[j] - g[j];
      }
      double sy = dot(s, yv);
      double ss = dot(s, s);
      double yy = dot(yv, yv);
      if (sy > 1e-10 * std::sqrt(ss * yy)) {
        size_t slot;
        if (count < m_hist) {
          slot = (head + count) % m_hist;
          count++;
        } else {
          slot = head;
          head = (head + 1) % m_hist;
        }
        s_hist[slot].swap(s);
        y_hist[slot].swap(yv);
        rho_hist[slot] = 1.0 / sy;
      }

      w.swap(w_try);
      g.swap(g_try);
      f = f_try;
    }
  }
};
