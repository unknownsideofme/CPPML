#include "../src/Classification.h"
#include "test_helpers.h"
#include <stdexcept>
#include <vector>

static void test_metrics_and_scores() {
  // tp=2, tn=2, fp=1, fn=1 -> acc=4/6, prec=2/3, rec=2/3, f1=2/3
  std::vector<double> y_true{1, 1, 1, 0, 0, 0};
  std::vector<double> y_pred{1, 1, 0, 1, 0, 0};
  Classification c(y_true, y_pred);
  CHECK(approx(c.accuracy(), 4.0 / 6.0));
  CHECK(approx(c.precision(), 2.0 / 3.0));
  CHECK(approx(c.recall(), 2.0 / 3.0));
  CHECK(approx(c.f1_score(), 2.0 / 3.0));

  auto s = c.scores();
  CHECK(s.size() == 4);
  CHECK(approx(s[0], c.accuracy()) && approx(s[1], c.precision()) &&
        approx(s[2], c.recall()) && approx(s[3], c.f1_score()));

  // Asymmetric counts: tp=1, fp=2, fn=0, tn=1 -> prec=1/3, rec=1.0, f1=0.5
  c.calculate({1, 0, 0, 0}, {1, 1, 1, 0});
  CHECK(approx(c.accuracy(), 0.5));
  CHECK(approx(c.precision(), 1.0 / 3.0));
  CHECK(approx(c.recall(), 1.0));
  CHECK(approx(c.f1_score(), 0.5));

  // Different fp vs fn catches swapped denominators: tp=1, fp=0, fn=2, tn=1 -> prec=1, rec=1/3
  c.calculate({1, 1, 1, 0}, {1, 0, 0, 0});
  CHECK(approx(c.precision(), 1.0));
  CHECK(approx(c.recall(), 1.0 / 3.0));
  CHECK(approx(c.f1_score(), 0.5));
  std::cout << "[PASS] test_metrics_and_scores\n";
}

static void test_edge_and_negative_cases() {
  // Empty inputs -> all zero, no division by zero.
  Classification empty({}, {});
  CHECK(empty.accuracy() == 0.0 && empty.precision() == 0.0 &&
        empty.recall() == 0.0 && empty.f1_score() == 0.0);

  // Zero positives predicted & zero actual positives.
  Classification all_tn({0, 0}, {0, 0});
  CHECK(all_tn.accuracy() == 1.0 && all_tn.precision() == 0.0 &&
        all_tn.recall() == 0.0 && all_tn.f1_score() == 0.0);

  // All wrong -> precision=0, recall=0, f1=0.
  Classification all_wrong({1, 0}, {0, 1});
  CHECK(all_wrong.accuracy() == 0.0 && all_wrong.precision() == 0.0 &&
        all_wrong.recall() == 0.0 && all_wrong.f1_score() == 0.0);

  CHECK(throws<std::invalid_argument>([&] { Classification bad({1}, {1, 0}); }));
  CHECK(throws<std::invalid_argument>([&] { Classification bad({2}, {1}); }, "i=0"));
  CHECK(throws<std::invalid_argument>([&] { Classification bad({1}, {0.5}); }, "i=0"));
  std::cout << "[PASS] test_edge_and_negative_cases\n";
}

int main() {
  test_metrics_and_scores();
  test_edge_and_negative_cases();
  std::cout << "ALL Classification TESTS PASSED\n";
}
