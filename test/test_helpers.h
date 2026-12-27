#pragma once
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>

// Never stripped by -DNDEBUG (unlike C assert).
#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #cond "\n";  \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

template <typename Exc, typename Fn>
static bool throws(Fn fn, const std::string &expected_substr = "") {
  try {
    fn();
    return false;
  } catch (const Exc &e) {
    return expected_substr.empty() ||
           std::string(e.what()).find(expected_substr) != std::string::npos;
  }
}

template <typename Fn>
static std::string capture_stdout(Fn fn) {
  std::ostringstream buf;
  auto *old = std::cout.rdbuf(buf.rdbuf());
  fn();
  std::cout.rdbuf(old);
  return buf.str();
}

static inline bool approx(double a, double b, double eps = 1e-9) {
  return std::fabs(a - b) < eps;
}
