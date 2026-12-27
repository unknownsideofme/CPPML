#include "../src/Table.h"
#include "../src/csv_reader.h"
#include <algorithm>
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

static bool approx(double a, double b, double eps = 1e-9) {
  return std::fabs(a - b) < eps;
}

static void test_dimensions_and_num() {
  Table empty;
  CHECK(empty.isEmpty());
  CHECK(empty.rowsize() == 0 && empty.colsize() == 0 && empty.size() == 0);

  Table t;
  t.table = {{1.5, std::string("NEAR BAY")}, {-2.0, std::string("INLAND")}};
  CHECK(!t.isEmpty());
  CHECK(t.rowsize() == 2 && t.colsize() == 2 && t.size() == 4);
  CHECK(t.num(0, 0) == 1.5 && t.num(1, 0) == -2.0);
  CHECK(throws<std::runtime_error>([&] { (void)t.num(0, 1); }, "r=0, c=1"));
  CHECK(throws<std::runtime_error>([&] { (void)t.num(1, 1); }, "r=1, c=1"));
  std::cout << "[PASS] test_dimensions_and_num\n";
}

static void test_range_stats() {
  std::unique_ptr<Table> t(CSVReader::read_csv("demo.csv"));
  CHECK(t->colmin(1, 0, 99) == 1.0 && t->colmax(1, 0, 99) == 5.0);
  CHECK(t->colmin(0, 0, 0) == 678.0 && t->colmax(0, 0, 0) == 678.0);
  CHECK(approx(t->colmean(0, 0, 1), (678.0 + 2048.0) / 2.0));
  CHECK(approx(t->colmean(0, 2, 2), 1809.0));

  CHECK(t->rowmin(0, 0, 4) == 5.0 && t->rowmax(0, 0, 4) == 157453.85);
  CHECK(approx(t->rowmean(0, 0, 2), (678.0 + 5.0 + 11.0) / 3.0));
  CHECK(approx(t->rowmean(0, 1, 1), 5.0));

  CHECK(throws<std::out_of_range>([&] { (void)t->colmax(-1, 0, 1); }));
  CHECK(throws<std::out_of_range>([&] { (void)t->colmax(5, 0, 1); }));
  CHECK(throws<std::out_of_range>([&] { (void)t->colmin(0, 5, 2); }));
  CHECK(throws<std::out_of_range>([&] { (void)t->colmean(0, 0, 100); }));
  CHECK(throws<std::out_of_range>([&] { (void)t->rowmax(-1, 0, 1); }));
  CHECK(throws<std::out_of_range>([&] { (void)t->rowmax(100, 0, 1); }));
  CHECK(throws<std::out_of_range>([&] { (void)t->rowmin(0, 0, 5); }));
  CHECK(throws<std::out_of_range>([&] { (void)t->rowmean(0, 3, 2); }));

  Table mixed;
  mixed.table = {{1.0}, {std::string("x")}};
  CHECK(throws<std::runtime_error>([&] { (void)mixed.colmax(0, 0, 1); }, "r=1, c=0"));
  std::cout << "[PASS] test_range_stats\n";
}

static void test_split_and_scaling() {
  Table t;
  t.table = {{10.0, 100.0}, {30.0, 200.0}};
  auto y = t.split(1);
  CHECK(y.size() == 2 && y[0] == 100.0 && y[1] == 200.0);
  CHECK(t.colsize() == 1 && t.num(0, 0) == 10.0 && t.num(1, 0) == 30.0);
  CHECK(throws<std::out_of_range>([&] { (void)t.split(-1); }));
  CHECK(throws<std::out_of_range>([&] { (void)t.split(1); }));

  // z-score scale + apply_scale on test without leakage.
  Table tr, te;
  tr.table = {{0.0, std::string("A")}, {2.0, std::string("B")}}; // col 0: mean=1, sd=1
  te.table = {{4.0, std::string("C")}};
  auto stats = tr.scale();
  CHECK(approx(stats[0].first, 1.0) && approx(stats[0].second, 1.0));
  CHECK(approx(tr.num(0, 0), -1.0) && approx(tr.num(1, 0), 1.0));
  CHECK(std::get<std::string>(tr.table[0][1]) == "A");

  te.apply_scale(stats);
  CHECK(approx(te.num(0, 0), 3.0));
  CHECK(std::get<std::string>(te.table[0][1]) == "C");
  CHECK(throws<std::invalid_argument>([&] { te.apply_scale({}); }));

  // Constant column scales to 0 (no NaN).
  Table flat;
  flat.table = {{5.0}, {5.0}};
  auto fstats = flat.scale();
  CHECK(approx(fstats[0].first, 5.0) && fstats[0].second == 0.0);
  CHECK(flat.num(0, 0) == 0.0 && flat.num(1, 0) == 0.0);

  Table apply_flat;
  apply_flat.table = {{9.0}};
  apply_flat.apply_scale(fstats);
  CHECK(apply_flat.num(0, 0) == 0.0);

  // min_max_scale skips string columns and handles constant columns.
  Table mm;
  mm.table = {{10.0, 5.0, std::string("x")}, {30.0, 5.0, std::string("y")}};
  mm.min_max_scale();
  CHECK(mm.num(0, 0) == 0.0 && mm.num(1, 0) == 1.0);
  CHECK(mm.num(0, 1) == 0.0 && mm.num(1, 1) == 0.0);
  CHECK(std::get<std::string>(mm.table[1][2]) == "y");

  // Mixed-type column (row 0 numeric, row 1 string) throws with context.
  Table bad;
  bad.table = {{1.0}, {std::string("N/A")}};
  CHECK(throws<std::runtime_error>([&] { bad.scale(); }, "r=1, c=0"));

  // Empty table scaling is a safe no-op.
  Table empty;
  CHECK(empty.scale().empty());
  empty.apply_scale({});
  empty.min_max_scale();
  std::cout << "[PASS] test_split_and_scaling\n";
}

static void test_train_split() {
  std::unique_ptr<Table> orig(CSVReader::read_csv("demo.csv"));
  std::unique_ptr<Table> orig2(CSVReader::read_csv("demo.csv"));
  auto expected = orig->table;
  std::sort(expected.begin(), expected.end());

  Table a_tr, a_te, b_tr, b_te;
  orig->test_train_split(&a_tr, &a_te, 0.2);
  orig2->test_train_split(&b_tr, &b_te, 0.2);
  CHECK(a_tr.rowsize() == 80 && a_te.rowsize() == 20 && orig->isEmpty());
  CHECK(a_tr.table == b_tr.table && a_te.table == b_te.table); // reproducible seed 255

  auto combined = a_tr.table;
  combined.insert(combined.end(), a_te.table.begin(), a_te.table.end());
  std::sort(combined.begin(), combined.end());
  CHECK(combined == expected);

  // train == this aliasing is safe.
  Table t, te;
  t.table = {{1.0}, {2.0}, {3.0}, {4.0}};
  t.test_train_split(&t, &te, 0.5);
  CHECK(t.rowsize() == 2 && te.rowsize() == 2);

  // ratio 0.0 and 1.0 + empty table.
  Table tr, te2, empty;
  empty.test_train_split(&tr, &te2, 0.2);
  CHECK(tr.isEmpty() && te2.isEmpty());
  t.test_train_split(&tr, &te2, 0.0);
  CHECK(tr.rowsize() == 2 && te2.isEmpty());
  tr.test_train_split(&tr, &te2, 1.0);
  CHECK(tr.isEmpty() && te2.rowsize() == 2);

  // rand_int bounds.
  for (int i = 0; i < 50; i++) {
    size_t r = tr.rand_int(3, 7);
    CHECK(r >= 3 && r <= 7);
  }

  // Negative cases.
  CHECK(throws<std::invalid_argument>([&] { t.test_train_split(nullptr, &te, 0.2); }));
  CHECK(throws<std::invalid_argument>([&] { t.test_train_split(&tr, nullptr, 0.2); }));
  CHECK(throws<std::invalid_argument>([&] { t.test_train_split(&tr, &t, 0.2); }));
  CHECK(throws<std::invalid_argument>([&] { t.test_train_split(&tr, &tr, 0.2); }));
  CHECK(throws<std::invalid_argument>([&] { t.test_train_split(&tr, &te, -0.01); }));
  CHECK(throws<std::invalid_argument>([&] { t.test_train_split(&tr, &te, 1.01); }));
  std::cout << "[PASS] test_train_split\n";
}

static void test_head_tail() {
  std::unique_ptr<Table> t(CSVReader::read_csv("demo.csv"));
  auto h = capture_stdout([&] { t->head(); });
  auto tl = capture_stdout([&] { t->tail(); });
  CHECK(std::count(h.begin(), h.end(), '\n') == 25);
  CHECK(std::count(tl.begin(), tl.end(), '\n') == 25);
  CHECK(h.rfind("678,5,11,16.61,", 0) == 0);
  CHECK(tl.find("779,5,0,8.8,") != std::string::npos);

  Table mixed;
  mixed.table = {{1.0, std::string("NEAR BAY")}, {2.0, std::string("INLAND")}};
  CHECK(capture_stdout([&] { mixed.head(); }) == "1,NEAR BAY\n2,INLAND\n");
  CHECK(capture_stdout([&] { mixed.tail(1); }) == "2,INLAND\n");
  CHECK(capture_stdout([&] { mixed.head(0); }).empty());
  CHECK(capture_stdout([&] { mixed.tail(0); }).empty());

  Table empty;
  CHECK(capture_stdout([&] { empty.head(); }).empty());
  CHECK(capture_stdout([&] { empty.tail(); }).empty());
  std::cout << "[PASS] test_head_tail\n";
}

int main() {
  test_dimensions_and_num();
  test_range_stats();
  test_split_and_scaling();
  test_train_split();
  test_head_tail();
  std::cout << "ALL Table TESTS PASSED\n";
}
