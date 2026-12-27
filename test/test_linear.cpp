#include "../src/Linear.h"
#include "../src/csv_reader.h"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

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

static bool approx(double a, double b, double eps = 1e-6) {
  return std::fabs(a - b) < eps;
}

static void test_predict_cost_and_gradient() {
  Table x;
  x.table = {{1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}};
  std::vector<double> y{10.0, 20.0, 30.0};
  Linear m(&x, y);

  // Initial weights are all zero -> predictions are zero.
  auto h0 = m.predict(&x);
  CHECK(h0.size() == 3 && h0[0] == 0.0 && h0[1] == 0.0 && h0[2] == 0.0);

  // Half-MSE: (100 + 400 + 900) / (2 * 3) = 1400 / 6.
  CHECK(approx(m.cost(h0, y), 1400.0 / 6.0));
  CHECK(approx(m.cost(y, y), 0.0));

  // Exact analytical gradient at w = 0:
  // dJ/dw0 = mean(h - y) = -20
  // dJ/dw1 = mean((h - y) * x0) = (-10 - 60 - 150) / 3 = -220 / 3
  // dJ/dw2 = mean((h - y) * x1) = (-20 - 80 - 180) / 3 = -280 / 3
  auto g = m.gradient(&x, h0, y);
  CHECK(g.size() == 3);
  CHECK(approx(g[0], -20.0));
  CHECK(approx(g[1], -220.0 / 3.0));
  CHECK(approx(g[2], -280.0 / 3.0));

  // Negative cases.
  Table wrong_cols;
  wrong_cols.table = {{1.0}, {2.0}, {3.0}};
  std::vector<double> bad_y{1.0, 2.0};
  CHECK(throws<std::invalid_argument>([&] { Linear bad(&x, bad_y); }));
  CHECK(throws<std::invalid_argument>([&] { (void)m.predict(&wrong_cols); }));
  CHECK(throws<std::invalid_argument>([&] { (void)m.cost({}, {}); }));
  CHECK(throws<std::invalid_argument>([&] { (void)m.cost(h0, bad_y); }));
  CHECK(throws<std::invalid_argument>([&] { (void)m.gradient(&wrong_cols, h0, y); }));
  CHECK(throws<std::invalid_argument>([&] { (void)m.gradient(&x, h0, bad_y); }));

  Table non_num;
  non_num.table = {{std::string("oops"), 1.0}};
  CHECK(throws<std::runtime_error>([&] { (void)m.predict(&non_num); }, "r=0, c=0"));
  std::cout << "[PASS] test_predict_cost_and_gradient\n";
}

static void test_optimise_exact_fit() {
  // Exact linear relationship: y = 3 + 2*x0 - 4*x1
  Table x;
  std::vector<double> y;
  for (int i = -2; i <= 2; i++) {
    for (int j = -2; j <= 2; j++) {
      x.table.push_back({double(i), double(j)});
      y.push_back(3.0 + 2.0 * i - 4.0 * j);
    }
  }
  Linear m(&x, y);
  double c0 = m.cost(m.predict(&x), y);

  // epochs == 0 must leave weights/cost untouched and print nothing.
  auto out0 = capture_stdout([&] { m.optimise(&x, y, 0); });
  CHECK(out0.empty());
  CHECK(approx(m.cost(m.predict(&x), y), c0));

  // epochs == 1 prints a completed 100% progress bar.
  auto out1 = capture_stdout([&] { m.optimise(&x, y, 1); });
  CHECK(out1 == "\r[==============================] 100%\n");

  // Full training drives error near zero and recovers predictions accurately.
  capture_stdout([&] { m.optimise(&x, y, 5000); });
  auto pred = m.predict(&x);
  CHECK(m.cost(pred, y) < 1e-8);
  for (size_t i = 0; i < y.size(); i++) CHECK(approx(pred[i], y[i], 1e-3));
  std::cout << "[PASS] test_optimise_exact_fit\n";
}

static void test_optimise_demo_and_errors() {
  std::unique_ptr<Table> t(CSVReader::read_csv("demo.csv"));
  auto y = t->split(static_cast<int>(t->colsize()) - 1);
  t->scale();
  Linear m(t.get(), y);

  double c0 = m.cost(m.predict(t.get()), y);
  auto bar = capture_stdout([&] { m.optimise(t.get(), y, 1000); });
  CHECK(bar.find("[==============================] 100%\n") != std::string::npos);

  double c1 = m.cost(m.predict(t.get()), y);
  CHECK(std::isfinite(c1) && c1 < c0);
  CHECK(std::fabs(c1 - 70315961.63) < 1.0);

  auto bad_y = y;
  bad_y.pop_back();
  CHECK(throws<std::invalid_argument>([&] { m.optimise(t.get(), bad_y, 1); }));
  Table empty;
  CHECK(throws<std::invalid_argument>([&] { m.optimise(&empty, {}, 1); }));
  std::cout << "[PASS] test_optimise_demo_and_errors\n";
}

int main() {
  test_predict_cost_and_gradient();
  test_optimise_exact_fit();
  test_optimise_demo_and_errors();
  std::cout << "ALL Linear TESTS PASSED\n";
}
