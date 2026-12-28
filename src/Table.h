#pragma once
#include "Stats.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using Column = std::variant<std::vector<double>, std::vector<std::string>>;

class Table {
public:
  // Column-major storage: cols[col][row]. Numeric columns store plain contiguous doubles.
  std::vector<Column> cols;

  bool isEmpty() const { return rowsize() == 0; }
  size_t colsize() const { return cols.size(); }
  size_t rowsize() const {
    return cols.empty() ? 0 : std::visit([](const auto &v) { return v.size(); }, cols[0]);
  }
  size_t size() const { return rowsize() * colsize(); }

  bool is_numeric(size_t c) const {
    return std::holds_alternative<std::vector<double>>(cols[c]);
  }

  std::vector<double> &num_col(size_t c) {
    if (c >= cols.size())
      throw std::out_of_range("column out of bounds: c=" + std::to_string(c));
    if (auto *v = std::get_if<std::vector<double>>(&cols[c])) return *v;
    throw std::runtime_error("non-numeric column at c=" + std::to_string(c));
  }
  const std::vector<double> &num_col(size_t c) const {
    if (c >= cols.size())
      throw std::out_of_range("column out of bounds: c=" + std::to_string(c));
    if (auto *v = std::get_if<std::vector<double>>(&cols[c])) return *v;
    throw std::runtime_error("non-numeric column at c=" + std::to_string(c));
  }
  const std::vector<std::string> &str_col(size_t c) const {
    if (c >= cols.size())
      throw std::out_of_range("column out of bounds: c=" + std::to_string(c));
    if (auto *v = std::get_if<std::vector<std::string>>(&cols[c])) return *v;
    throw std::runtime_error("non-string column at c=" + std::to_string(c));
  }

  double num(size_t r, size_t c) const {
    if (c >= cols.size())
      throw std::out_of_range("column out of bounds: c=" + std::to_string(c));
    if (auto *v = std::get_if<std::vector<double>>(&cols[c])) return (*v)[r];
    throw std::runtime_error("non-numeric cell at r=" + std::to_string(r) +
                             ", c=" + std::to_string(c));
  }

  double colmax(int idx, size_t l, size_t r) const {
    if (idx < 0 || static_cast<size_t>(idx) >= colsize() || l > r || r >= rowsize())
      throw std::out_of_range("Index out of bounds");
    const auto &col = num_col(static_cast<size_t>(idx));
    double ans = col[l];
    for (size_t i = l + 1; i <= r; i++) ans = std::max(ans, col[i]);
    return ans;
  }
  double colmin(int idx, size_t l, size_t r) const {
    if (idx < 0 || static_cast<size_t>(idx) >= colsize() || l > r || r >= rowsize())
      throw std::out_of_range("Index out of bounds");
    const auto &col = num_col(static_cast<size_t>(idx));
    double ans = col[l];
    for (size_t i = l + 1; i <= r; i++) ans = std::min(ans, col[i]);
    return ans;
  }
  double colmean(int idx, size_t l, size_t r) const {
    if (idx < 0 || static_cast<size_t>(idx) >= colsize() || l > r || r >= rowsize())
      throw std::out_of_range("Index out of bounds");
    const auto &col = num_col(static_cast<size_t>(idx));
    double ans = col[l];
    for (size_t i = l + 1; i <= r; i++) ans += col[i];
    return ans / (r - l + 1);
  }

  double rowmax(int idx, size_t l, size_t r) const {
    if (idx < 0 || static_cast<size_t>(idx) >= rowsize() || l > r || r >= colsize())
      throw std::out_of_range("Index out of bounds");
    double ans = num(static_cast<size_t>(idx), l);
    for (size_t i = l + 1; i <= r; i++)
      ans = std::max(ans, num(static_cast<size_t>(idx), i));
    return ans;
  }
  double rowmin(int idx, size_t l, size_t r) const {
    if (idx < 0 || static_cast<size_t>(idx) >= rowsize() || l > r || r >= colsize())
      throw std::out_of_range("Index out of bounds");
    double ans = num(static_cast<size_t>(idx), l);
    for (size_t i = l + 1; i <= r; i++)
      ans = std::min(ans, num(static_cast<size_t>(idx), i));
    return ans;
  }
  double rowmean(int idx, size_t l, size_t r) const {
    if (idx < 0 || static_cast<size_t>(idx) >= rowsize() || l > r || r >= colsize())
      throw std::out_of_range("Index out of bounds");
    double ans = num(static_cast<size_t>(idx), l);
    for (size_t i = l + 1; i <= r; i++) ans += num(static_cast<size_t>(idx), i);
    return ans / (r - l + 1);
  }

  // O(1) column move (only erases one element from the outer cols vector).
  std::vector<double> split(int idx) {
    if (idx < 0 || static_cast<size_t>(idx) >= colsize())
      throw std::out_of_range("Index out of bounds");
    size_t c = static_cast<size_t>(idx);
    std::vector<double> ans = std::move(num_col(c));
    cols.erase(cols.begin() + static_cast<ptrdiff_t>(c));
    return ans;
  }

  std::vector<std::pair<double, double>> scale() {
    size_t m = rowsize(), n = colsize();
    std::vector<std::pair<double, double>> stats(n, {0.0, 0.0});
    if (m == 0) return stats;
    for (size_t j = 0; j < n; j++) {
      if (!is_numeric(j)) continue;
      const auto &col = num_col(j);
      double sum = 0.0;
      for (double v : col) sum += v;
      double mean = sum / static_cast<double>(m);
      double var = 0.0;
      for (double v : col) {
        double d = v - mean;
        var += d * d;
      }
      stats[j] = {mean, std::sqrt(var / static_cast<double>(m))};
    }
    apply_scale(stats);
    return stats;
  }

  void apply_scale(const std::vector<std::pair<double, double>> &stats) {
    size_t m = rowsize(), n = colsize();
    if (m == 0) return;
    if (stats.size() != n) throw std::invalid_argument("scaler column mismatch");
    for (size_t j = 0; j < n; j++) {
      if (!is_numeric(j)) continue;
      auto &col = num_col(j);
      auto [mean, sd] = stats[j];
      if (sd == 0.0) {
        std::fill(col.begin(), col.end(), 0.0);
      } else {
        double inv_sd = 1.0 / sd;
        for (double &v : col) v = (v - mean) * inv_sd;
      }
    }
  }

  // shortcut: scales in place without returning min/max; return stats when scaling test/new data.
  void min_max_scale() {
    if (rowsize() == 0) return;
    for (size_t j = 0; j < colsize(); j++) {
      if (is_numeric(j)) Stats<double>::min_max_scaling(num_col(j));
    }
  }

  // shortcut: fixed seed 255 for reproducible splits; pass a seed or use std::mt19937 if needed.
  size_t rand_int(size_t lower, size_t upper) const {
    return std::rand() % (upper - lower + 1) + lower;
  }

  void test_train_split(Table *train, Table *test, double ratio) {
    if (!train || !test)
      throw std::invalid_argument("null table pointer");
    if (test == this || test == train)
      throw std::invalid_argument("test must be distinct from source and train");
    if (ratio < 0.0 || ratio > 1.0)
      throw std::invalid_argument("ratio must be in [0, 1]");
    std::srand(255);

    size_t m = rowsize(), n = colsize();
    size_t test_size = static_cast<size_t>(m * ratio);
    test->cols.clear();
    test->cols.reserve(n);
    for (size_t j = 0; j < n; j++) {
      if (is_numeric(j)) {
        std::vector<double> dst;
        dst.reserve(test_size);
        test->cols.emplace_back(std::move(dst));
      } else {
        std::vector<std::string> dst;
        dst.reserve(test_size);
        test->cols.emplace_back(std::move(dst));
      }
    }

    // Generate swap indices once, then swap-and-pop every column in lockstep.
    std::vector<size_t> picks(test_size);
    size_t rem = m;
    for (size_t i = 0; i < test_size; i++) {
      picks[i] = rand_int(0, rem - 1);
      rem--;
    }
    for (size_t j = 0; j < n; j++) {
      std::visit(
          [&](auto &src) {
            using Vec = std::decay_t<decltype(src)>;
            auto &dst = std::get<Vec>(test->cols[j]);
            for (size_t idx : picks) {
              dst.push_back(std::move(src[idx]));
              if (idx + 1 != src.size()) src[idx] = std::move(src.back());
              src.pop_back();
            }
          },
          cols[j]);
    }
    if (train != this) train->cols = std::move(cols);
  }

  void head(size_t n = 25) const { print_rows(0, std::min(n, rowsize())); }
  void tail(size_t n = 25) const {
    size_t m = rowsize();
    print_rows(n < m ? m - n : 0, m);
  }

  std::vector<double> flatten() const {
    size_t m = rowsize(), n = colsize();
    std::vector<double> ans(m * n);
    for (size_t j = 0; j < n; j++) {
      const auto &col = num_col(j);
      for (size_t i = 0; i < m; i++) ans[i * n + j] = col[i];
    }
    return ans;
  }

  std::vector<double> flatten_col_major() const {
    size_t m = rowsize(), n = colsize();
    std::vector<double> ans(m * n);
    for (size_t j = 0; j < n; j++) {
      const auto &col = num_col(j);
      std::copy_n(col.data(), m, ans.data() + j * m);
    }
    return ans;
  }
  // void one_hot_encode( Table* data , std::vector<size_t> cols){
  //   set<T> s1 ; 
  // }

private:
  void print_rows(size_t start, size_t end) const {
    size_t n = colsize();
    for (size_t i = start; i < end; i++) {
      for (size_t j = 0; j < n; j++) {
        if (j) std::cout << ",";
        std::visit([i](const auto &col) { std::cout << col[i]; }, cols[j]);
      }
      std::cout << "\n";
    }
  }
};
