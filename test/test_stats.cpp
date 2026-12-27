#include "../src/Stats.h"
#include <cmath>
#include <cstdlib>
#include <iostream>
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

static bool approx(double a, double b, double eps = 1e-9) {
  return std::fabs(a - b) < eps;
}

static void test_summary_stats() {
  std::vector<double> v{1.0, 3.0};
  CHECK(approx(Stats<double>::mean(v), 2.0));
  CHECK(approx(Stats<double>::variance(v), 1.0));
  CHECK(approx(Stats<double>::std_deviation(v), 1.0));

  std::vector<double> v2{2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0};
  CHECK(approx(Stats<double>::mean(v2), 5.0));
  CHECK(approx(Stats<double>::variance(v2), 4.0));
  CHECK(approx(Stats<double>::std_deviation(v2), 2.0));

  std::vector<double> single{42.0};
  CHECK(approx(Stats<double>::mean(single), 42.0));
  CHECK(approx(Stats<double>::variance(single), 0.0));
  CHECK(approx(Stats<double>::std_deviation(single), 0.0));
  std::cout << "[PASS] test_summary_stats\n";
}

static void test_min_max_scaling() {
  std::vector<double> v{10.0, 20.0, 30.0};
  Stats<double>::min_max_scaling(v);
  CHECK(approx(v[0], 0.0) && approx(v[1], 0.5) && approx(v[2], 1.0));

  std::vector<double> flat{7.0, 7.0};
  Stats<double>::min_max_scaling(flat);
  CHECK(flat[0] == 0.0 && flat[1] == 0.0);

  std::vector<double> empty;
  Stats<double>::min_max_scaling(empty);

  // 2D overload scales only the requested column.
  std::vector<std::vector<double>> m{{10.0, 100.0}, {30.0, 200.0}};
  Stats<double>::min_max_scaling(m, 0);
  CHECK(approx(m[0][0], 0.0) && approx(m[1][0], 1.0));
  CHECK(m[0][1] == 100.0 && m[1][1] == 200.0);

  std::vector<std::vector<double>> mflat{{5.0}, {5.0}};
  Stats<double>::min_max_scaling(mflat, 0);
  CHECK(mflat[0][0] == 0.0 && mflat[1][0] == 0.0);

  std::vector<std::vector<double>> mempty;
  Stats<double>::min_max_scaling(mempty, 0);
  CHECK(throws<std::out_of_range>([&] { Stats<double>::min_max_scaling(m, 2); }));
  std::cout << "[PASS] test_min_max_scaling\n";
}

static void test_std_scaling() {
  std::vector<double> v{1.0, 3.0};
  Stats<double>::std_scaling(v);
  CHECK(approx(v[0], -1.0) && approx(v[1], 1.0));

  std::vector<double> flat{4.0, 4.0};
  Stats<double>::std_scaling(flat);
  CHECK(flat[0] == 0.0 && flat[1] == 0.0);

  std::vector<double> empty;
  Stats<double>::std_scaling(empty);

  // 2D overload scales only the requested column.
  std::vector<std::vector<double>> m{{1.0, 99.0}, {3.0, 199.0}};
  Stats<double>::std_scaling(m, 0);
  CHECK(approx(m[0][0], -1.0) && approx(m[1][0], 1.0));
  CHECK(m[0][1] == 99.0 && m[1][1] == 199.0);

  std::vector<std::vector<double>> mflat{{5.0}, {5.0}};
  Stats<double>::std_scaling(mflat, 0);
  CHECK(mflat[0][0] == 0.0 && mflat[1][0] == 0.0);

  std::vector<std::vector<double>> mempty;
  Stats<double>::std_scaling(mempty, 0);
  CHECK(throws<std::out_of_range>([&] { Stats<double>::std_scaling(m, 2); }));
  std::cout << "[PASS] test_std_scaling\n";
}

static void test_rmse() {
  CHECK(approx(Stats<double>::rmse({1.0, 2.0}, {1.0, 6.0}), std::sqrt(8.0)));
  CHECK(approx(Stats<double>::rmse({3.0, 4.0}, {3.0, 4.0}), 0.0));
  CHECK(throws<std::invalid_argument>([&] { (void)Stats<double>::rmse({}, {}); }));
  CHECK(throws<std::invalid_argument>([&] { (void)Stats<double>::rmse({1.0}, {1.0, 2.0}); }));
  std::cout << "[PASS] test_rmse\n";
}

int main() {
  test_summary_stats();
  test_min_max_scaling();
  test_std_scaling();
  test_rmse();
  std::cout << "ALL Stats TESTS PASSED\n";
}
