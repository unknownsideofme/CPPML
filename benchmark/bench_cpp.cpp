#include "../src/Classification.h"
#include "../src/Linear.h"
#include "../src/Logistic.h"
#include "../src/Stats.h"
#include "../src/Table.h"
#include "../src/csv_reader.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

template <typename Setup, typename Fn>
static double median_ms(int runs, Setup setup, Fn fn) {
  std::vector<double> samples;
  samples.reserve(runs);
  for (int i = 0; i < runs; i++) {
    setup();
    auto t0 = std::chrono::steady_clock::now();
    fn();
    auto t1 = std::chrono::steady_clock::now();
    samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

static void dump_split(const std::string &path, const Table &x,
                       const std::vector<double> &y) {
  std::ofstream out(path);
  out << std::setprecision(17);
  size_t m = x.rowsize(), n = x.colsize();
  for (size_t i = 0; i < m; i++) {
    for (size_t j = 0; j < n; j++) out << x.num(i, j) << ",";
    out << y[i] << "\n";
  }
}

int main(int argc, char **argv) {
  constexpr int runs = 5;
  int epochs = (argc > 1) ? std::atoi(argv[1]) : 10000;
  double split_ratio = (argc > 2) ? std::atof(argv[2]) : 0.2;
  std::string dump_dir = (argc > 3) ? argv[3] : "";

  // Time read_csv without counting the destruction of the previous Table.
  std::unique_ptr<Table> base;
  double read_ms = median_ms(
      runs, [&] { base.reset(); },
      [&] { base.reset(CSVReader::read_csv("datasets/housing.csv", {"ocean_proximity"})); });

  // Time split+scale without counting the deep copy of base.
  Table tmp, tr_tmp, te_tmp;
  double scale_ms = median_ms(
      runs, [&] { tmp = *base; },
      [&] {
        tmp.test_train_split(&tr_tmp, &te_tmp, split_ratio);
        tr_tmp.split(static_cast<int>(tr_tmp.colsize()) - 1);
        te_tmp.split(static_cast<int>(te_tmp.colsize()) - 1);
        auto scaler = tr_tmp.scale();
        te_tmp.apply_scale(scaler);
      });

  // Prepare one fixed split (optionally dump raw split so Python evaluates the exact same rows).
  Table tr, te;
  base->test_train_split(&tr, &te, split_ratio);
  auto y_tr = tr.split(static_cast<int>(tr.colsize()) - 1);
  auto y_te = te.split(static_cast<int>(te.colsize()) - 1);
  if (!dump_dir.empty()) {
    dump_split(dump_dir + "/train.csv", tr, y_tr);
    dump_split(dump_dir + "/test.csv", te, y_te);
  }
  auto scaler = tr.scale();
  te.apply_scale(scaler);

  // Time only optimise() (evaluation happens outside the timer).
  std::ostringstream sink;
  Linear trained(&tr, y_tr);
  auto *old = std::cout.rdbuf(sink.rdbuf());
  double opt_ms = median_ms(
      runs, [&] { trained = Linear(&tr, y_tr); },
      [&] { trained.optimise(&tr, y_tr, epochs); });
  std::cout.rdbuf(old);

  double train_rmse = std::sqrt(2.0 * trained.cost(trained.predict(&tr), y_tr));
  double test_rmse = Stats<double>::rmse(trained.predict(&te), y_te);

  // Time closed-form LAPACKE OLS solver (Linear::train).
  Linear lapack_model(&tr, y_tr);
  double lapack_ms = median_ms(
      runs, [&] { lapack_model = Linear(&tr, y_tr); },
      [&] { lapack_model.train(&tr, y_tr); });
  double lapack_train_rmse =
      std::sqrt(2.0 * lapack_model.cost(lapack_model.predict(&tr), y_tr));
  double lapack_test_rmse =
      Stats<double>::rmse(lapack_model.predict(&te), y_te);

  volatile double keep = 0.0;
  double pred_ms = median_ms(
      runs, [] {},
      [&] {
        auto p = trained.predict(&te);
        keep = p[0];
      });
  (void)keep;

  std::cout << std::fixed << std::setprecision(4);
  std::cout << "read_ms=" << read_ms << "\n"
            << "split_scale_ms=" << scale_ms << "\n"
            << "train_ms=" << opt_ms << "\n"
            << "lapack_train_ms=" << lapack_ms << "\n"
            << "predict_ms=" << pred_ms << "\n"
            << "train_rmse=" << train_rmse << "\n"
            << "test_rmse=" << test_rmse << "\n"
            << "lapack_train_rmse=" << lapack_train_rmse << "\n"
            << "lapack_test_rmse=" << lapack_test_rmse << "\n";

  // Logistic Regression benchmark on datasets/bank.csv (matching runfiles/logistic.cpp).
  std::unique_ptr<Table> bank(CSVReader::read_csv(
      "datasets/bank.csv",
      {"day_of_week", "emp.var.rate", "cons.price.idx", "cons.conf.idx",
       "euribor3m", "nr.employed"},
      ';'));
  bank->label_encode({}, {"loan", "housing", "default", "y"});
  bank->one_hot_encode({}, {"job", "marital", "education", "contact", "month", "poutcome"});
  Table b_tr, b_te;
  bank->test_train_split(&b_tr, &b_te, split_ratio);
  auto by_tr = b_tr.split(static_cast<int>(b_tr.colsize()) - 1);
  auto by_te = b_te.split(static_cast<int>(b_te.colsize()) - 1);
  if (!dump_dir.empty()) {
    dump_split(dump_dir + "/bank_train.csv", b_tr, by_tr);
    dump_split(dump_dir + "/bank_test.csv", b_te, by_te);
  }
  auto b_scaler = b_tr.scale();
  b_te.apply_scale(b_scaler);

  Logistic log_m(&b_tr, by_tr, 1.0);
  double log_train_ms = median_ms(
      runs, [&] { log_m = Logistic(&b_tr, by_tr, 1.0); },
      [&] { log_m.train(&b_tr, by_tr, 100, 1e-4); });
  double log_pred_ms = median_ms(
      runs, [] {},
      [&] {
        auto p = log_m.predict(&b_te);
        keep = p[0];
      });
  auto log_proba = log_m.predict_proba(&b_te);
  auto log_pred = log_m.predict(&b_te);
  double log_loss_val = log_m.cost(log_proba, by_te);
  auto log_scores = Classification(by_te, log_pred).scores();
  std::cout << "log_train_ms=" << log_train_ms << "\n"
            << "log_pred_ms=" << log_pred_ms << "\n"
            << "log_loss=" << log_loss_val << "\n"
            << "log_acc=" << log_scores[0] << "\n"
            << "log_prec=" << log_scores[1] << "\n"
            << "log_rec=" << log_scores[2] << "\n"
            << "log_f1=" << log_scores[3] << "\n";
}
