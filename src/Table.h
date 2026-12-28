#pragma once
#include "Stats.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>
#include <map> 

using Column = std::variant<std::vector<double>, std::vector<std::string>>;

class Table {
public:
  // Column-major storage: cols[col][row]. Numeric columns store plain contiguous doubles.
  std::vector<Column> cols;
  std::map<std::string, size_t> col_name ; 

  bool isEmpty() const { return rowsize() == 0; }
  size_t colsize() const { return cols.size(); }
  size_t rowsize() const {
    return cols.empty() ? 0 : std::visit([](const auto &v) { return v.size(); }, cols[0]);
  }
  size_t size() const { return rowsize() * colsize(); }

  bool is_numeric(size_t c) const {
    if (c >= cols.size())
      throw std::out_of_range("column out of bounds: c=" + std::to_string(c));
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
    if (auto *v = std::get_if<std::vector<double>>(&cols[c])) {
      if (r >= v->size())
        throw std::out_of_range("row out of bounds: r=" + std::to_string(r));
      return (*v)[r];
    }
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
    if (lower > upper)
      throw std::invalid_argument("lower must be <= upper");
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

  std::vector<double> flatten_row_major() const {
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
  // Replaces each target column with K binary (0.0/1.0) one-hot columns (works for double or std::string).
  // Uses std::visit + unordered_map (one lookup per row) for O(m) average time per column.
  void one_hot_encode(const std::vector<size_t> &target_idxs = {},
                      const std::vector<std::string> &target_names = {}) {
    if (target_idxs.empty() && target_names.empty()) return;
    auto idxs = resolve_cols(target_idxs, target_names, true);
    size_t m = rowsize();
    if (m == 0) return;

    for (size_t c : idxs) {
      std::vector<Column> enc_cols;
      std::visit(
          [&](const auto &src) {
            using T = typename std::decay_t<decltype(src)>::value_type;
            std::unordered_map<T, size_t> id;
            std::vector<size_t> codes(m);
            for (size_t r = 0; r < m; r++) {
              auto [it, _] = id.try_emplace(src[r], id.size());
              codes[r] = it->second;
            }
            size_t k = id.size();
            std::vector<std::vector<double>> enc(k, std::vector<double>(m, 0.0));
            for (size_t r = 0; r < m; r++) enc[codes[r]][r] = 1.0;
            enc_cols.reserve(k);
            for (auto &ec : enc) enc_cols.emplace_back(std::move(ec));
          },
          cols[c]);
      size_t k = enc_cols.size();
      auto pos = cols.erase(cols.begin() + static_cast<ptrdiff_t>(c));
      cols.insert(pos, std::make_move_iterator(enc_cols.begin()),
                  std::make_move_iterator(enc_cols.end()));
      if (!col_name.empty()) {
        for (auto it = col_name.begin(); it != col_name.end();) {
          if (it->second == c) {
            it = col_name.erase(it);
          } else {
            if (it->second > c) it->second += (k - 1);
            ++it;
          }
        }
      }
    }
  }

  // Replaces each column in place with a single numeric column of integer IDs (0, 1, 2, ...).
  // Note: imposes an arbitrary ordering; prefer one_hot_encode() for linear regression.
  void label_encode(const std::vector<size_t> &target_idxs = {},
                    const std::vector<std::string> &target_names = {}) {
    if (target_idxs.empty() && target_names.empty()) return;
    auto idxs = resolve_cols(target_idxs, target_names, false);
    size_t m = rowsize();
    if (m == 0) return;

    for (size_t c : idxs) {
      std::vector<double> encoded(m);
      std::visit(
          [&](const auto &src) {
            using T = typename std::decay_t<decltype(src)>::value_type;
            std::unordered_map<T, double> id;
            for (size_t r = 0; r < m; r++) {
              auto [it, _] = id.try_emplace(src[r], static_cast<double>(id.size()));
              encoded[r] = it->second;
            }
          },
          cols[c]);
      cols[c] = std::move(encoded);
    }
  }

  void drop_cols(const std::vector<size_t> &target_idxs = {},
                 const std::vector<std::string> &target_names = {}) {
    if (target_idxs.empty() && target_names.empty()) return;
    auto idxs = resolve_cols(target_idxs, target_names, true);
    for (size_t c : idxs)
      cols.erase(cols.begin() + static_cast<ptrdiff_t>(c));
    if (!col_name.empty()) {
      std::map<std::string, size_t> updated;
      for (const auto &[name, idx] : col_name) {
        if (std::binary_search(idxs.begin(), idxs.end(), idx, std::greater<size_t>()))
          continue;
        size_t shift = 0;
        for (size_t d : idxs)
          if (d < idx) shift++;
        updated[name] = idx - shift;
      }
      col_name = std::move(updated);
    }
  }

  void drop_rows(const std::vector<size_t> &target_rows) {
    if (target_rows.empty()) return;
    size_t m = rowsize();
    std::vector<bool> drop(m, false);
    for (size_t r : target_rows) {
      if (r >= m)
        throw std::out_of_range("row out of bounds: r=" + std::to_string(r));
      drop[r] = true;
    }
    for (auto &col : cols) {
      std::visit(
          [&](auto &v) {
            size_t w = 0;
            for (size_t r = 0; r < m; r++) {
              if (!drop[r]) {
                if (w != r) v[w] = std::move(v[r]);
                w++;
              }
            }
            v.resize(w);
          },
          col);
    }
  }

private:
  std::vector<size_t> resolve_cols(const std::vector<size_t> &target_idxs,
                                   const std::vector<std::string> &target_names,
                                   bool sort_desc_dedup) const {
    std::vector<size_t> out;
    out.reserve(target_idxs.size() + target_names.size());
    for (size_t c : target_idxs) {
      if (c >= cols.size())
        throw std::out_of_range("column out of bounds: c=" + std::to_string(c));
      out.push_back(c);
    }
    for (const auto &name : target_names) {
      auto it = col_name.find(name);
      if (it == col_name.end())
        throw std::out_of_range("unknown column: " + name);
      if (it->second >= cols.size())
        throw std::out_of_range("column out of bounds: c=" + std::to_string(it->second));
      out.push_back(it->second);
    }
    if (sort_desc_dedup) {
      std::sort(out.begin(), out.end(), std::greater<size_t>());
      out.erase(std::unique(out.begin(), out.end()), out.end());
    }
    return out;
  }

  void print_rows(size_t start, size_t end) const {
    size_t n = colsize();
    if (!col_name.empty() && start < end) {
      std::vector<std::string> names(n);
      for (const auto &[name, idx] : col_name) {
        if (idx < n) names[idx] = name;
      }
      for (size_t j = 0; j < n; j++) {
        if (j) std::cout << ",";
        std::cout << names[j];
      }
      std::cout << "\n";
    }
    for (size_t i = start; i < end; i++) {
      for (size_t j = 0; j < n; j++) {
        if (j) std::cout << ",";
        std::visit([i](const auto &col) { std::cout << col[i]; }, cols[j]);
      }
      std::cout << "\n";
    }
  }
};
