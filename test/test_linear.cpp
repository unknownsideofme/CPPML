#include "../src/Linear.h"
#include "../src/csv_reader.h"
#include "test_helpers.h"
#include <memory>
#include <stdexcept>
#include <vector>

static void test_predict_cost_and_gradient() {
  Table x;
  x.cols = {std::vector<double>{1.0, 3.0, 5.0},
            std::vector<double>{2.0, 4.0, 6.0}};
  std::vector<double> y{10.0, 20.0, 30.0};
  Linear m(&x, y);

  auto h0 = m.predict(&x);
  CHECK(h0.size() == 3 && h0[0] == 0.0 && h0[1] == 0.0 && h0[2] == 0.0);

  CHECK(approx(m.cost(h0, y), 1400.0 / 6.0));
  CHECK(approx(m.cost(y, y), 0.0));

  auto g = m.gradient(&x, h0, y);
  CHECK(g.size() == 3);
  CHECK(approx(g[0], -20.0));
  CHECK(approx(g[1], -220.0 / 3.0));
  CHECK(approx(g[2], -280.0 / 3.0));

  Table wrong_cols;
  wrong_cols.cols = {std::vector<double>{1.0, 2.0, 3.0}};
  std::vector<double> bad_y{1.0, 2.0};
  CHECK(throws<std::invalid_argument>([&] { Linear bad(nullptr, y); }));
  CHECK(throws<std::invalid_argument>([&] { Linear bad(&x, bad_y); }));
  CHECK(throws<std::invalid_argument>([&] { (void)m.predict(nullptr); }));
  CHECK(throws<std::invalid_argument>([&] { (void)m.predict(&wrong_cols); }));
  CHECK(throws<std::invalid_argument>([&] { (void)m.cost({}, {}); }));
  CHECK(throws<std::invalid_argument>([&] { (void)m.cost(h0, bad_y); }));
  CHECK(throws<std::invalid_argument>([&] { (void)m.gradient(nullptr, h0, y); }));
  CHECK(throws<std::invalid_argument>([&] { (void)m.gradient(&wrong_cols, h0, y); }));
  CHECK(throws<std::invalid_argument>([&] { (void)m.gradient(&x, h0, bad_y); }));

  Table non_num;
  non_num.cols = {std::vector<std::string>{"oops"}, std::vector<double>{1.0}};
  CHECK(throws<std::runtime_error>([&] { (void)m.predict(&non_num); }, "c=0"));
  CHECK(throws<std::runtime_error>([&] { m.optimise(&non_num, {1.0}, 1); }, "c=0"));
  CHECK(throws<std::invalid_argument>([&] { m.optimise(nullptr, y, 1); }));
  CHECK(throws<std::invalid_argument>([&] { m.optimise(&x, y, -1); }));
  CHECK(throws<std::invalid_argument>([&] { m.train(nullptr, y); }));
  std::cout << "[PASS] test_predict_cost_and_gradient\n";
}

static void test_optimise_exact_fit() {
  Table x;
  std::vector<double> c0_vec, c1_vec, y;
  for (int i = -2; i <= 2; i++) {
    for (int j = -2; j <= 2; j++) {
      c0_vec.push_back(double(i));
      c1_vec.push_back(double(j));
      y.push_back(3.0 + 2.0 * i - 4.0 * j);
    }
  }
  x.cols = {std::move(c0_vec), std::move(c1_vec)};
  Linear m(&x, y);
  double c0 = m.cost(m.predict(&x), y);

  auto out0 = capture_stdout([&] { m.optimise(&x, y, 0); });
  CHECK(out0.empty());
  CHECK(approx(m.cost(m.predict(&x), y), c0));

  auto out1 = capture_stdout([&] { m.optimise(&x, y, 1); });
  CHECK(out1 == "\r[==============================] 100%\n");

  capture_stdout([&] { m.optimise(&x, y, 5000); });
  auto pred = m.predict(&x);
  CHECK(m.cost(pred, y) < 1e-8);
  for (size_t i = 0; i < y.size(); i++) CHECK(approx(pred[i], y[i], 1e-3));
  std::cout << "[PASS] test_optimise_exact_fit\n";
}

static void test_optimise_demo_and_errors() {
  std::unique_ptr<Table> t(CSVReader::read_csv("datasets/demo.csv"));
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

static void test_train_lapack() {
  Table x;
  std::vector<double> c0_vec, c1_vec, y;
  for (int i = -2; i <= 2; i++) {
    for (int j = -2; j <= 2; j++) {
      c0_vec.push_back(double(i));
      c1_vec.push_back(double(j));
      y.push_back(3.0 + 2.0 * i - 4.0 * j);
    }
  }
  x.cols = {std::move(c0_vec), std::move(c1_vec)};
  auto y_orig = y;
  Linear m(&x, y);
  m.train(&x, y);
  CHECK(y == y_orig);
  auto pred = m.predict(&x);
  CHECK(m.cost(pred, y) < 1e-18);
  for (size_t i = 0; i < y.size(); i++) CHECK(approx(pred[i], y[i]));

  // Underdetermined system (rows=2 < cols=3) exercises rhs.resize(ldb).
  Table small;
  small.cols = {std::vector<double>{1.0, 3.0}, std::vector<double>{2.0, 5.0}};
  std::vector<double> sy{10.0, 20.0};
  Linear sm(&small, sy);
  sm.train(&small, sy);
  auto sp = sm.predict(&small);
  CHECK(approx(sp[0], 10.0) && approx(sp[1], 20.0));

  // Unscaled demo.csv hits exact OLS optimum directly.
  std::unique_ptr<Table> t(CSVReader::read_csv("datasets/demo.csv"));
  auto dy = t->split(static_cast<int>(t->colsize()) - 1);
  Linear dm(t.get(), dy);
  dm.train(t.get(), dy);
  double c = dm.cost(dm.predict(t.get()), dy);
  CHECK(std::isfinite(c) && c < 70315600.0);

  // Negative cases.
  Table empty, wrong_cols;
  wrong_cols.cols = {std::vector<double>{1.0, 2.0}};
  CHECK(throws<std::invalid_argument>([&] { dm.train(&empty, {}); }));
  CHECK(throws<std::invalid_argument>([&] { dm.train(t.get(), sy); }));
  CHECK(throws<std::invalid_argument>([&] { dm.train(&wrong_cols, sy); }));

  Table non_num;
  non_num.cols = {std::vector<std::string>{"oops"}, std::vector<double>{1.0}};
  Linear nm(&non_num, {1.0});
  CHECK(throws<std::runtime_error>([&] { nm.train(&non_num, {1.0}); }, "c=0"));
  std::cout << "[PASS] test_train_lapack\n";
}

int main() {
  test_predict_cost_and_gradient();
  test_optimise_exact_fit();
  test_optimise_demo_and_errors();
  test_train_lapack();
  std::cout << "ALL Linear TESTS PASSED\n";
}
