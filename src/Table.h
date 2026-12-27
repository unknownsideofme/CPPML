#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "Stats.h"
#include <string>
#include <utility>
#include <variant>

using Cell = std::variant<double, std::string>;

class Table {
public:
  std::vector<std::vector<Cell>> table;

  bool isEmpty() { return table.empty(); }
  size_t size() { return rowsize() * colsize(); }
  size_t colsize() { return table.empty() ? 0 : table[0].size(); }
  size_t rowsize() { return table.size(); }

  double num(size_t r, size_t c) const {
    if (auto *v = std::get_if<double>(&table[r][c])) return *v;
    throw std::runtime_error("non-numeric cell at r=" + std::to_string(r) +
                             ", c=" + std::to_string(c));
  }

  double colmax(int idx, size_t l, size_t r) {
    if (idx < 0 || static_cast<size_t>(idx) >= colsize() || l > r ||
        r >= rowsize()) {
      throw std::out_of_range("Index out of bounds");
    }
    double ans = num(l, idx);
    for (size_t i = l + 1; i <= r; i++) {
      ans = std::max(ans, num(i, idx));
    }
    return ans;
  }
  double colmin(int idx, size_t l, size_t r) {
    if (idx < 0 || static_cast<size_t>(idx) >= colsize() || l > r ||
        r >= rowsize()) {
      throw std::out_of_range("Index out of bounds");
    }
    double ans = num(l, idx);
    for (size_t i = l + 1; i <= r; i++) {
      ans = std::min(ans, num(i, idx));
    }
    return ans;
  }
  double colmean(int idx, size_t l, size_t r) {
    if (idx < 0 || static_cast<size_t>(idx) >= colsize() || l > r ||
        r >= rowsize()) {
      throw std::out_of_range("Index out of bounds");
    }
    double ans = num(l, idx);
    for (size_t i = l + 1; i <= r; i++) {
      ans += num(i, idx);
    }
    return ans / (r - l + 1);
  }

  double rowmax(int idx, size_t l, size_t r) {
    if (idx < 0 || static_cast<size_t>(idx) >= rowsize() || l > r ||
        r >= colsize()) {
      throw std::out_of_range("Index out of bounds");
    }
    double ans = num(idx, l);
    for (size_t i = l + 1; i <= r; i++) {
      ans = std::max(ans, num(idx, i));
    }
    return ans;
  }
  double rowmin(int idx, size_t l, size_t r) {
    if (idx < 0 || static_cast<size_t>(idx) >= rowsize() || l > r ||
        r >= colsize()) {
      throw std::out_of_range("Index out of bounds");
    }
    double ans = num(idx, l);
    for (size_t i = l + 1; i <= r; i++) {
      ans = std::min(ans, num(idx, i));
    }
    return ans;
  }
  double rowmean(int idx, size_t l, size_t r) {
    if (idx < 0 || static_cast<size_t>(idx) >= rowsize() || l > r ||
        r >= colsize()) {
      throw std::out_of_range("Index out of bounds");
    }
    double ans = num(idx, l);
    for (size_t i = l + 1; i <= r; i++) {
      ans += num(idx, i);
    }
    return ans / (r - l + 1);
  }
  std::vector<double> split(int idx) {
    std::vector<double> ans;
    if (idx < 0 || static_cast<size_t>(idx) >= colsize()) {
      throw std::out_of_range("Index out of bounds");
    }
    for (size_t i = 0; i < rowsize(); i++) {
      ans.push_back(num(i, idx));
      this->table[i].erase(this->table[i].begin() + idx);
    }
    return ans;
  }

  std::vector<std::pair<double, double>> scale() {
    size_t m = rowsize(), n = colsize();
    std::vector<std::pair<double, double>> stats(n, {0.0, 0.0});
    if (m == 0) return stats;
    for (size_t j = 0; j < n; j++) {
      if (!std::holds_alternative<double>(table[0][j])) continue;
      double mean = colmean(static_cast<int>(j), 0, m - 1);
      double var = 0.0;
      for (size_t i = 0; i < m; i++) {
        double d = num(i, j) - mean;
        var += d * d;
      }
      stats[j] = {mean, std::sqrt(var / m)};
    }
    apply_scale(stats);
    return stats;
  }

  void apply_scale(const std::vector<std::pair<double, double>> &stats) {
    size_t m = rowsize(), n = colsize();
    if (m == 0) return;
    if (stats.size() != n) throw std::invalid_argument("scaler column mismatch");
    for (size_t j = 0; j < n; j++) {
      if (!std::holds_alternative<double>(table[0][j])) continue;
      auto [mean, sd] = stats[j];
      for (size_t i = 0; i < m; i++)
        table[i][j] = (sd == 0.0) ? 0.0 : (num(i, j) - mean) / sd;
    }
  }

  // shortcut: scales in place without returning min/max; return stats when scaling test/new data.
  void min_max_scale() {
    size_t m = rowsize(), n = colsize();
    if (m == 0) return;
    Stats<double> stats;
    std::vector<double> col(m);
    for (size_t j = 0; j < n; j++) {
      if (!std::holds_alternative<double>(table[0][j])) continue;
      for (size_t i = 0; i < m; i++) col[i] = num(i, j);
      stats.min_max_scaling(col);
      for (size_t i = 0; i < m; i++) table[i][j] = col[i];
    }
  }
  // shortcut: fixed seed 255 for reproducible splits; pass a seed or use std::mt19937 if needed.
  size_t rand_int(size_t lower, size_t upper) {
    return std::rand() % (upper - lower + 1) + lower;
  }
  void test_train_split( Table *train, Table *test, double ratio) {
    if ( !train || !test)
      throw std::invalid_argument("null table pointer");
    if (test == this || test == train)
      throw std::invalid_argument("test must be distinct from source and train");
    if (ratio < 0.0 || ratio > 1.0)
      throw std::invalid_argument("ratio must be in [0, 1]");
    std::srand(255);
    test->table.clear();
    size_t test_size = static_cast<size_t>(this->rowsize() * ratio);
    test->table.reserve(test_size);
    for (size_t i = 0; i < test_size; i++) {
      size_t idx = rand_int(0, this->rowsize() - 1);
      test->table.push_back(std::move(this->table[idx]));
      if (idx + 1 != this->table.size())
        this->table[idx] = std::move(this->table.back());
      this->table.pop_back();   
    }
    if (train != this)
      train->table = std::move(this->table);
  }

  void head(size_t n = 25) const { print_rows(0, std::min(n, table.size())); }
  void tail(size_t n = 25) const {
    print_rows(n < table.size() ? table.size() - n : 0, table.size());
  }

  std::vector<double> flatten(){
    size_t n = this->size() ; 
    std::vector<double> ans(n) ;
    int k = 0;
    for(size_t i = 0 ; i < this->rowsize() ; i++){
      for(size_t j = 0 ; j < this->colsize() ; j++){
        ans[k++] = this->num(i,j) ;
      }
    }
    return ans ;
  }

private:
  void print_rows(size_t start, size_t end) const {
    for (size_t i = start; i < end; i++) {
      for (size_t j = 0; j < table[i].size(); j++) {
        if (j) std::cout << ",";
        std::visit([](const auto &v) { std::cout << v; }, table[i][j]);
      }
      std::cout << "\n";
    }
  }
};