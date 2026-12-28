#include "../src/Logistic.h"
#include "../src/csv_reader.h"
#include "test_helpers.h"
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

static void test_sigmoid_and_stability() {
  CHECK(approx(Logistic::sigmoid(0.0), 0.5));
  CHECK(approx(Logistic::sigmoid(-3.5), 1.0 - Logistic::sigmoid(3.5)));
  CHECK(Logistic::sigmoid(1000.0) == 1.0);
  CHECK(Logistic::sigmoid(-1000.0) == 0.0);
  CHECK(std::isfinite(Logistic::sigmoid(1000.0)));
  CHECK(std::isfinite(Logistic::sigmoid(-1000.0)));

  Table x;
  x.cols = {std::vector<double>{1.0, 2.0}};
  Logistic m(&x, {0.0, 1.0});
  double extreme = m.cost({0.0, 1.0}, {1.0, 0.0});
  CHECK(std::isfinite(extreme) && extreme > 30.0);
  CHECK(m.cost({1.0, 0.0}, {1.0, 0.0}) < 1e-14);
  std::cout << "[PASS] test_sigmoid_and_stability\n";
}

static void test_cost_gradient_and_validation() {
  Table x;
  x.cols = {std::vector<double>{1.0, -2.0, 3.0},
            std::vector<double>{0.5, 1.5, -0.5}};
  std::vector<double> y{1.0, 0.0, 1.0};
  Logistic m(&x, y);

  auto p0 = m.predict_proba(&x);
  CHECK(p0.size() == 3);
  for (double p : p0) CHECK(approx(p, 0.5));
  CHECK(approx(m.cost(p0, y), std::log(2.0)));

  auto pred0 = m.predict(&x);
  CHECK((pred0 == std::vector<double>{1.0, 1.0, 1.0}));
  auto pred_hi = m.predict(&x, 0.6);
  CHECK((pred_hi == std::vector<double>{0.0, 0.0, 0.0}));

  auto g = m.gradient(&x, p0, y);
  CHECK(g.size() == 3);
  CHECK(approx(g[0], -1.0 / 6.0));
  CHECK(approx(g[1], -3.0 / 3.0));
  CHECK(approx(g[2], 0.75 / 3.0));

  // Finite-difference check on gradient() at non-uniform probabilities.
  std::vector<double> z{0.4, -0.8, 1.2};
  std::vector<double> h_nz(z.size());
  for (size_t i = 0; i < z.size(); i++) h_nz[i] = Logistic::sigmoid(z[i]);
  auto g_nz = m.gradient(&x, h_nz, y);
  constexpr double eps = 1e-6;
  for (size_t j = 0; j < 3; j++) {
    std::vector<double> hp(3), hm(3);
    for (size_t i = 0; i < 3; i++) {
      double xij = (j == 0) ? 1.0 : x.num(i, j - 1);
      hp[i] = Logistic::sigmoid(z[i] + eps * xij);
      hm[i] = Logistic::sigmoid(z[i] - eps * xij);
    }
    double fd = (m.cost(hp, y) - m.cost(hm, y)) / (2.0 * eps);
    CHECK(approx(g_nz[j], fd, 1e-7));
  }

  // Negative cases.
  CHECK(throws<std::invalid_argument>([&] { Logistic bad(nullptr, y); }));
  CHECK(throws<std::invalid_argument>([&] { Logistic bad(&x, {0.0, 1.0}); }));
  CHECK(throws<std::invalid_argument>([&] { Logistic bad(&x, {0.0, 2.0, 1.0}); }, "i=1"));
  CHECK(throws<std::invalid_argument>([&] { Logistic bad(&x, {0.0, 0.5, 1.0}); }));
  CHECK(throws<std::invalid_argument>([&] { Logistic bad(&x, y, -1.0); }));
  Table wrong_cols;
  wrong_cols.cols = {std::vector<double>{1.0, 2.0, 3.0}};
  CHECK(throws<std::invalid_argument>([&] { (void)m.predict_proba(nullptr); }));
  CHECK(throws<std::invalid_argument>([&] { (void)m.predict(nullptr, 0.5); }));
  CHECK(throws<std::invalid_argument>([&] { (void)m.predict_proba(&wrong_cols); }));
  CHECK(throws<std::invalid_argument>([&] { (void)m.cost({}, {}); }));
  CHECK(throws<std::invalid_argument>([&] { (void)m.cost(p0, {0.0}); }));
  CHECK(throws<std::invalid_argument>([&] { (void)m.cost({0.5}, {2.0}); }, "i=0"));
  CHECK(throws<std::invalid_argument>(
      [&] { (void)m.cost({std::numeric_limits<double>::quiet_NaN()}, {0.0}); }));
  CHECK(throws<std::invalid_argument>(
      [&] { (void)m.cost({std::numeric_limits<double>::infinity()}, {0.0}); }));
  CHECK(throws<std::invalid_argument>(
      [&] { (void)m.cost({-std::numeric_limits<double>::infinity()}, {0.0}); }));
  CHECK(throws<std::invalid_argument>([&] { (void)m.gradient(&wrong_cols, p0, y); }));
  CHECK(throws<std::invalid_argument>([&] { m.train(&x, y, -1); }));
  CHECK(throws<std::invalid_argument>([&] { m.train(&x, y, 10, -1e-4); }));
  CHECK(throws<std::invalid_argument>([&] { m.train(&x, y, 10, 1e-4, 0); }));
  CHECK(throws<std::invalid_argument>([&] { m.train(&x, {0.0, 1.0, 2.0}); }));
  Table empty;
  CHECK(throws<std::invalid_argument>([&] { m.train(&empty, {}); }));

  Table nan_x;
  nan_x.cols = {std::vector<double>{1.0, std::numeric_limits<double>::quiet_NaN()}};
  Logistic nan_m(&nan_x, {0.0, 1.0});
  CHECK(throws<std::runtime_error>([&] { nan_m.train(&nan_x, {0.0, 1.0}); }));

  // Finite loss at w=0 (z=0), but gradient overflows to +inf across 4 rows.
  Table ovf_x;
  ovf_x.cols = {std::vector<double>{1e308, 1e308, 1e308, 1e308}};
  std::vector<double> ovf_y{0.0, 0.0, 0.0, 0.0};
  Logistic ovf_m(&ovf_x, ovf_y);
  CHECK(throws<std::runtime_error>([&] { ovf_m.train(&ovf_x, ovf_y); }, "gradient"));

  Table non_num;
  non_num.cols = {std::vector<std::string>{"a"}, std::vector<double>{1.0}};
  Logistic nm(&non_num, {1.0});
  CHECK(throws<std::runtime_error>([&] { nm.train(&non_num, {1.0}); }, "c=0"));
  std::cout << "[PASS] test_cost_gradient_and_validation\n";
}

static void test_train_lbfgs_separable_and_reg() {
  Table x;
  x.cols = {
      std::vector<double>{-3.0, -2.0, -1.5, -1.0, 1.0, 1.5, 2.0, 3.0},
      std::vector<double>{-1.0, 0.5, -0.5, 1.0, -1.0, 0.5, -0.5, 1.0},
  };
  std::vector<double> y{0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0};

  // max_iter = 0 leaves weights untouched at 0.
  Logistic m0(&x, y, 1.0);
  m0.train(&x, y, 0);
  CHECK((m0.weights() == std::vector<double>{0.0, 0.0, 0.0}));

  // Regularized L2 L-BFGS separates cleanly and lowers log loss sharply.
  Logistic m(&x, y, 1.0);
  double c0 = m.cost(m.predict_proba(&x), y);
  m.train(&x, y);
  double c1 = m.cost(m.predict_proba(&x), y);
  CHECK(std::isfinite(c1) && c1 < c0 && c1 < 0.25);
  CHECK(m.predict(&x) == y);
  CHECK(m.weights()[1] > 0.5);

  // Unregularized (lambda = 0) stays finite even on linearly separable data.
  Logistic mu(&x, y, 0.0);
  mu.train(&x, y, 100);
  for (double wi : mu.weights()) CHECK(std::isfinite(wi));
  CHECK(mu.predict(&x) == y);
  CHECK(mu.cost(mu.predict_proba(&x), y) < c1);

  // Stronger L2 shrinks feature weights w[1..n] while keeping bias w[0] unpenalized.
  Logistic mr(&x, y, 100.0);
  mr.train(&x, y, 100, 1e-6);
  CHECK(std::fabs(mr.weights()[1]) < std::fabs(m.weights()[1]) * 0.25);

  Table const_x;
  const_x.cols = {std::vector<double>{1.0, 1.0, 1.0, 1.0}};
  std::vector<double> const_y{1.0, 1.0, 1.0, 0.0};
  Logistic mb(&const_x, const_y, 1000.0);
  mb.train(&const_x, const_y, 100, 1e-6);
  CHECK(approx(mb.weights()[0], std::log(3.0), 1e-4));
  CHECK(std::fabs(mb.weights()[1]) < 1e-3);
  std::cout << "[PASS] test_train_lbfgs_separable_and_reg\n";
}

static void test_train_lbfgs_bank() {
  std::unique_ptr<Table> t(CSVReader::read_csv(
      "datasets/bank.csv",
      {"day_of_week", "emp.var.rate", "cons.price.idx", "cons.conf.idx",
       "euribor3m", "nr.employed"},
      ';'));
  t->label_encode({}, {"loan", "housing", "default", "y"});
  t->one_hot_encode({}, {"job", "marital", "education", "contact", "month", "poutcome"});
  auto y = t->split(static_cast<int>(t->colsize()) - 1);
  t->scale();

  // Small ring history (m_hist=3) and tight iteration budget exercise wrap-around and gamma scaling.
  Logistic m(t.get(), y, 1.0);
  double c0 = m.cost(m.predict_proba(t.get()), y);
  m.train(t.get(), y, 20, 1e-6, 3);
  double c20 = m.cost(m.predict_proba(t.get()), y);
  CHECK(std::isfinite(c20) && c20 < c0 && c20 < 0.2286);

  // Finish converging to verify exact weights and accuracy on bank.csv.
  m.train(t.get(), y, 80, 1e-6, 3);
  auto pred = m.predict(t.get());
  double c1 = m.cost(m.predict_proba(t.get()), y);
  CHECK(approx(m.weights()[0], -2.89006, 1e-3));
  CHECK(approx(m.weights()[1], 0.06745, 1e-3));

  size_t correct = 0;
  for (size_t i = 0; i < y.size(); i++)
    if (pred[i] == y[i]) correct++;
  double acc = static_cast<double>(correct) / static_cast<double>(y.size());
  CHECK(acc > 0.905);
  std::cout << "[PASS] test_train_lbfgs_bank (acc=" << acc << ", loss=" << c1 << ")\n";
}

int main() {
  test_sigmoid_and_stability();
  test_cost_gradient_and_validation();
  test_train_lbfgs_separable_and_reg();
  test_train_lbfgs_bank();
  std::cout << "ALL Logistic TESTS PASSED\n";
}
