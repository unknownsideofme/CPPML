#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "Stats.h"

class Table {
public:
  std::vector<std::vector<double>> table;

  bool isEmpty() { return table.empty(); }
  size_t size() { return rowsize() * colsize(); }
  size_t colsize() { return table.empty() ? 0 : table[0].size(); }
  size_t rowsize() { return table.size(); }

  double colmax(int idx, size_t l, size_t r) {
    if (idx < 0 || static_cast<size_t>(idx) >= colsize() || l > r ||
        r >= rowsize()) {
      throw std::out_of_range("Index out of bounds");
    }
    double ans = this->table[l][idx];
    for (size_t i = l + 1; i <= r; i++) {
      ans = std::max(ans, this->table[i][idx]);
    }
    return ans;
  }
  double colmin(int idx, size_t l, size_t r) {
    if (idx < 0 || static_cast<size_t>(idx) >= colsize() || l > r ||
        r >= rowsize()) {
      throw std::out_of_range("Index out of bounds");
    }
    double ans = this->table[l][idx];
    for (size_t i = l + 1; i <= r; i++) {
      ans = std::min(ans, this->table[i][idx]);
    }
    return ans;
  }
  double colmean(int idx, size_t l, size_t r) {
    if (idx < 0 || static_cast<size_t>(idx) >= colsize() || l > r ||
        r >= rowsize()) {
      throw std::out_of_range("Index out of bounds");
    }
    double ans = this->table[l][idx];
    for (size_t i = l + 1; i <= r; i++) {
      ans += this->table[i][idx];
    }
    return ans / (r - l + 1);
  }

  double rowmax(int idx, size_t l, size_t r) {
    if (idx < 0 || static_cast<size_t>(idx) >= rowsize() || l > r ||
        r >= colsize()) {
      throw std::out_of_range("Index out of bounds");
    }
    double ans = this->table[idx][l];
    for (size_t i = l + 1; i <= r; i++) {
      ans = std::max(ans, this->table[idx][i]);
    }
    return ans;
  }
  double rowmin(int idx, size_t l, size_t r) {
    if (idx < 0 || static_cast<size_t>(idx) >= rowsize() || l > r ||
        r >= colsize()) {
      throw std::out_of_range("Index out of bounds");
    }
    double ans = this->table[idx][l];
    for (size_t i = l + 1; i <= r; i++) {
      ans = std::min(ans, this->table[idx][i]);
    }
    return ans;
  }
  double rowmean(int idx, size_t l, size_t r) {
    if (idx < 0 || static_cast<size_t>(idx) >= rowsize() || l > r ||
        r >= colsize()) {
      throw std::out_of_range("Index out of bounds");
    }
    double ans = this->table[idx][l];
    for (size_t i = l + 1; i <= r; i++) {
      ans += this->table[idx][i];
    }
    return ans / (r - l + 1);
  }
  std::vector<double> split(int idx) {
    std::vector<double> ans;
    if (idx < 0 || static_cast<size_t>(idx) >= colsize()) {
      throw std::out_of_range("Index out of bounds");
    }
    for (size_t i = 0; i < rowsize(); i++) {
      ans.push_back(this->table[i][idx]);
      this->table[i].erase(this->table[i].begin() + idx);
    }
    return ans;
  }

  // shortcut: scales in place without returning mean/std; return stats when predicting on new data.
  void scale() {
    Stats<double> stats;
    for (size_t j = 0; j < colsize(); j++) stats.std_scaling(table, j);
  }

  // shortcut: scales in place without returning min/max; return stats when scaling test/new data.
  void min_max_scale() {
    Stats<double> stats;
    for (size_t j = 0; j < colsize(); j++) stats.min_max_scaling(table, j);
  }
  // shortcut: fixed seed 255 for reproducible splits; pass a seed or use std::mt19937 if needed.
  size_t rand_int(size_t lower, size_t upper) {
    return std::rand() % (upper - lower + 1) + lower;
  }
  void test_train_split( Table *train, Table *test, double ratio) {
    if ( !train || !test)
      throw std::invalid_argument("null table pointer");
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

private:
  void print_rows(size_t start, size_t end) const {
    for (size_t i = start; i < end; i++) {
      for (size_t j = 0; j < table[i].size(); j++)
        std::cout << (j ? "," : "") << table[i][j];
      std::cout << "\n";
    }
  }
};