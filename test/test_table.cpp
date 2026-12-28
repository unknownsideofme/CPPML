#include "../src/Table.h"
#include "../src/csv_reader.h"
#include "test_helpers.h"
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

static void test_dimensions_and_num() {
  Table empty;
  CHECK(empty.isEmpty());
  CHECK(empty.rowsize() == 0 && empty.colsize() == 0 && empty.size() == 0);

  Table t;
  t.cols = {std::vector<double>{1.5, -2.0},
            std::vector<std::string>{"NEAR BAY", "INLAND"}};
  CHECK(!t.isEmpty());
  CHECK(t.rowsize() == 2 && t.colsize() == 2 && t.size() == 4);
  CHECK(t.is_numeric(0) && !t.is_numeric(1));
  CHECK(t.num(0, 0) == 1.5 && t.num(1, 0) == -2.0);
  CHECK(t.str_col(1)[0] == "NEAR BAY" && t.str_col(1)[1] == "INLAND");
  const Table &ct = t;
  CHECK(ct.num_col(0)[0] == 1.5 && ct.num_col(0)[1] == -2.0);
  CHECK(throws<std::runtime_error>([&] { (void)ct.num_col(1); }, "c=1"));
  CHECK(throws<std::out_of_range>([&] { (void)ct.num_col(2); }));
  CHECK(throws<std::runtime_error>([&] { (void)t.num(0, 1); }, "r=0, c=1"));
  CHECK(throws<std::runtime_error>([&] { (void)t.num(1, 1); }, "r=1, c=1"));
  CHECK(throws<std::out_of_range>([&] { (void)t.num(0, 2); }));
  CHECK(throws<std::out_of_range>([&] { (void)t.num(2, 0); }));
  CHECK(throws<std::out_of_range>([&] { (void)t.is_numeric(2); }));
  CHECK(throws<std::runtime_error>([&] { (void)t.num_col(1); }, "c=1"));
  CHECK(throws<std::out_of_range>([&] { (void)t.num_col(2); }));
  CHECK(throws<std::runtime_error>([&] { (void)t.str_col(0); }, "c=0"));
  CHECK(throws<std::out_of_range>([&] { (void)t.str_col(2); }));
  std::cout << "[PASS] test_dimensions_and_num\n";
}

static void test_range_stats() {
  std::unique_ptr<Table> t(CSVReader::read_csv("datasets/demo.csv"));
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

  Table str_tbl;
  str_tbl.cols = {std::vector<std::string>{"a", "b"}};
  CHECK(throws<std::runtime_error>([&] { (void)str_tbl.colmax(0, 0, 1); }, "c=0"));
  std::cout << "[PASS] test_range_stats\n";
}

static void test_split_and_scaling() {
  Table t;
  t.cols = {std::vector<double>{10.0, 30.0}, std::vector<double>{100.0, 200.0}};
  auto y = t.split(1);
  CHECK(y.size() == 2 && y[0] == 100.0 && y[1] == 200.0);
  CHECK(t.colsize() == 1 && t.num(0, 0) == 10.0 && t.num(1, 0) == 30.0);
  CHECK(throws<std::out_of_range>([&] { (void)t.split(-1); }));
  CHECK(throws<std::out_of_range>([&] { (void)t.split(1); }));

  // z-score scale + apply_scale on test without leakage.
  Table tr, te;
  tr.cols = {std::vector<double>{0.0, 2.0}, std::vector<std::string>{"A", "B"}};
  te.cols = {std::vector<double>{4.0}, std::vector<std::string>{"C"}};
  auto stats = tr.scale();
  CHECK(approx(stats[0].first, 1.0) && approx(stats[0].second, 1.0));
  CHECK(approx(tr.num(0, 0), -1.0) && approx(tr.num(1, 0), 1.0));
  CHECK(tr.str_col(1)[0] == "A");

  te.apply_scale(stats);
  CHECK(approx(te.num(0, 0), 3.0));
  CHECK(te.str_col(1)[0] == "C");
  CHECK(throws<std::invalid_argument>([&] { te.apply_scale({}); }));

  // Constant column scales to 0 (no NaN).
  Table flat;
  flat.cols = {std::vector<double>{5.0, 5.0}};
  auto fstats = flat.scale();
  CHECK(approx(fstats[0].first, 5.0) && fstats[0].second == 0.0);
  CHECK(flat.num(0, 0) == 0.0 && flat.num(1, 0) == 0.0);

  Table apply_flat;
  apply_flat.cols = {std::vector<double>{9.0}};
  apply_flat.apply_scale(fstats);
  CHECK(apply_flat.num(0, 0) == 0.0);

  // min_max_scale skips string columns and handles constant columns.
  Table mm;
  mm.cols = {std::vector<double>{10.0, 30.0},
             std::vector<double>{5.0, 5.0},
             std::vector<std::string>{"x", "y"}};
  mm.min_max_scale();
  CHECK(mm.num(0, 0) == 0.0 && mm.num(1, 0) == 1.0);
  CHECK(mm.num(0, 1) == 0.0 && mm.num(1, 1) == 0.0);
  CHECK(mm.str_col(2)[1] == "y");

  // Flatten helpers (row-major and col-major), including non-numeric throw.
  Table f;
  f.cols = {std::vector<double>{1.0, 3.0}, std::vector<double>{2.0, 4.0}};
  CHECK((f.flatten_row_major() == std::vector<double>{1.0, 2.0, 3.0, 4.0}));
  CHECK((f.flatten_col_major() == std::vector<double>{1.0, 3.0, 2.0, 4.0}));
  Table f_str;
  f_str.cols = {std::vector<std::string>{"a", "b"}};
  CHECK(throws<std::runtime_error>([&] { (void)f_str.flatten_row_major(); }));
  CHECK(throws<std::runtime_error>([&] { (void)f_str.flatten_col_major(); }));

  // Empty table scaling is a safe no-op.
  Table empty;
  CHECK(empty.scale().empty());
  empty.apply_scale({});
  empty.min_max_scale();
  std::cout << "[PASS] test_split_and_scaling\n";
}

static std::vector<std::vector<double>> rows_of(const Table &t) {
  std::vector<std::vector<double>> out(t.rowsize(), std::vector<double>(t.colsize()));
  for (size_t i = 0; i < t.rowsize(); i++)
    for (size_t j = 0; j < t.colsize(); j++)
      out[i][j] = t.num(i, j);
  return out;
}

static void test_train_split() {
  std::unique_ptr<Table> orig(CSVReader::read_csv("datasets/demo.csv"));
  std::unique_ptr<Table> orig2(CSVReader::read_csv("datasets/demo.csv"));
  auto expected = rows_of(*orig);
  std::sort(expected.begin(), expected.end());

  Table a_tr, a_te, b_tr, b_te;
  orig->test_train_split(&a_tr, &a_te, 0.2);
  orig2->test_train_split(&b_tr, &b_te, 0.2);
  CHECK(a_tr.rowsize() == 80 && a_te.rowsize() == 20 && orig->isEmpty());
  CHECK(a_tr.cols == b_tr.cols && a_te.cols == b_te.cols); // reproducible seed 255

  auto combined = rows_of(a_tr);
  auto te_rows = rows_of(a_te);
  combined.insert(combined.end(), te_rows.begin(), te_rows.end());
  std::sort(combined.begin(), combined.end());
  CHECK(combined == expected);

  // Mixed-type string column stays aligned with numeric column during split.
  Table mt, mtr, mte;
  mt.cols = {std::vector<double>{1.0, 2.0, 3.0, 4.0},
             std::vector<std::string>{"s1", "s2", "s3", "s4"}};
  mt.test_train_split(&mtr, &mte, 0.5);
  CHECK(mtr.rowsize() == 2 && mte.rowsize() == 2);
  for (size_t i = 0; i < mtr.rowsize(); i++)
    CHECK(mtr.str_col(1)[i] == "s" + std::to_string(static_cast<int>(mtr.num(i, 0))));
  for (size_t i = 0; i < mte.rowsize(); i++)
    CHECK(mte.str_col(1)[i] == "s" + std::to_string(static_cast<int>(mte.num(i, 0))));

  // train == this aliasing is safe.
  Table t, te;
  t.cols = {std::vector<double>{1.0, 2.0, 3.0, 4.0}};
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

  for (int i = 0; i < 50; i++) {
    size_t r = tr.rand_int(3, 7);
    CHECK(r >= 3 && r <= 7);
  }

  CHECK(throws<std::invalid_argument>([&] { t.test_train_split(nullptr, &te, 0.2); }));
  CHECK(throws<std::invalid_argument>([&] { t.test_train_split(&tr, nullptr, 0.2); }));
  CHECK(throws<std::invalid_argument>([&] { t.test_train_split(&tr, &t, 0.2); }));
  CHECK(throws<std::invalid_argument>([&] { t.test_train_split(&tr, &tr, 0.2); }));
  CHECK(throws<std::invalid_argument>([&] { t.test_train_split(&tr, &te, -0.01); }));
  CHECK(throws<std::invalid_argument>([&] { t.test_train_split(&tr, &te, 1.01); }));
  CHECK(throws<std::invalid_argument>([&] { (void)tr.rand_int(7, 3); }));
  std::cout << "[PASS] test_train_split\n";
}

static void test_head_tail() {
  std::unique_ptr<Table> t(CSVReader::read_csv("datasets/demo.csv"));
  auto h = capture_stdout([&] { t->head(); });
  auto tl = capture_stdout([&] { t->tail(); });
  const std::string hdr = "area_sqft,bedrooms,age_years,distance_to_city_km,price\n";
  CHECK(std::count(h.begin(), h.end(), '\n') == 26);
  CHECK(std::count(tl.begin(), tl.end(), '\n') == 26);
  CHECK(h.rfind(hdr + "678,5,11,16.61,", 0) == 0);
  CHECK(tl.rfind(hdr, 0) == 0);
  CHECK(tl.find("779,5,0,8.8,") != std::string::npos);

  Table mixed;
  mixed.cols = {std::vector<double>{1.0, 2.0},
                std::vector<std::string>{"NEAR BAY", "INLAND"}};
  CHECK(capture_stdout([&] { mixed.head(); }) == "1,NEAR BAY\n2,INLAND\n");
  CHECK(capture_stdout([&] { mixed.tail(1); }) == "2,INLAND\n");
  mixed.col_name = {{"id", 0}, {"loc", 1}};
  CHECK(capture_stdout([&] { mixed.head(1); }) == "id,loc\n1,NEAR BAY\n");
  CHECK(capture_stdout([&] { mixed.tail(1); }) == "id,loc\n2,INLAND\n");
  CHECK(capture_stdout([&] { mixed.head(100); }) == "id,loc\n1,NEAR BAY\n2,INLAND\n");
  CHECK(capture_stdout([&] { mixed.tail(100); }) == "id,loc\n1,NEAR BAY\n2,INLAND\n");
  CHECK(capture_stdout([&] { mixed.head(0); }).empty());
  CHECK(capture_stdout([&] { mixed.tail(0); }).empty());

  Table empty;
  CHECK(capture_stdout([&] { empty.head(); }).empty());
  CHECK(capture_stdout([&] { empty.tail(); }).empty());
  std::cout << "[PASS] test_head_tail\n";
}

static void test_one_hot_encode() {
  // String column replaced in place between numeric columns.
  Table t;
  t.cols = {std::vector<double>{1.0, 2.0, 3.0, 4.0},
            std::vector<std::string>{"a", "b", "a", "c"},
            std::vector<double>{10.0, 20.0, 30.0, 40.0}};
  t.one_hot_encode({});
  CHECK(t.colsize() == 3 && !t.is_numeric(1));

  t.one_hot_encode({1});
  CHECK(t.colsize() == 5 && t.rowsize() == 4);
  CHECK((t.num_col(0) == std::vector<double>{1.0, 2.0, 3.0, 4.0}));
  CHECK((t.num_col(4) == std::vector<double>{10.0, 20.0, 30.0, 40.0}));
  for (size_t r = 0; r < 4; r++) {
    double row_sum = t.num(r, 1) + t.num(r, 2) + t.num(r, 3);
    CHECK(row_sum == 1.0);
  }
  CHECK((t.num_col(1) == std::vector<double>{1.0, 0.0, 1.0, 0.0}));
  CHECK((t.num_col(2) == std::vector<double>{0.0, 1.0, 0.0, 0.0}));
  CHECK((t.num_col(3) == std::vector<double>{0.0, 0.0, 0.0, 1.0}));

  // Multiple unsorted + duplicate targets (including numeric column).
  Table m;
  m.cols = {std::vector<double>{10.0, 20.0, 10.0},
            std::vector<double>{99.0, 88.0, 77.0},
            std::vector<std::string>{"x", "x", "y"}};
  m.one_hot_encode({2, 2, 0});
  CHECK(m.colsize() == 5);
  CHECK((m.num_col(0) == std::vector<double>{1.0, 0.0, 1.0}));
  CHECK((m.num_col(1) == std::vector<double>{0.0, 1.0, 0.0}));
  CHECK((m.num_col(2) == std::vector<double>{99.0, 88.0, 77.0}));
  CHECK((m.num_col(3) == std::vector<double>{1.0, 1.0, 0.0}));
  CHECK((m.num_col(4) == std::vector<double>{0.0, 0.0, 1.0}));

  // OOB throws without mutating.
  Table guard;
  guard.cols = {std::vector<std::string>{"a", "b"}};
  CHECK(throws<std::out_of_range>([&] { guard.one_hot_encode({0, 2}); }));
  CHECK(guard.colsize() == 1 && !guard.is_numeric(0));

  // Zero-row typed table is a no-op for in-bounds and throws for OOB.
  Table zrows;
  zrows.cols = {std::vector<std::string>{}};
  zrows.one_hot_encode({0});
  CHECK(zrows.colsize() == 1 && zrows.rowsize() == 0);
  CHECK(throws<std::out_of_range>([&] { zrows.one_hot_encode({1}); }));

  // Mixed index + name vectors (including duplicate 0/"a") update col_name indices.
  Table named;
  named.cols = {std::vector<double>{1.0, 2.0, 1.0},
                std::vector<std::string>{"x", "y", "x"},
                std::vector<double>{10.0, 20.0, 30.0}};
  named.col_name = {{"a", 0}, {"b", 1}, {"c", 2}};
  named.one_hot_encode({0}, {"a", "b"});
  CHECK(named.colsize() == 5);
  CHECK(named.col_name.count("a") == 0 && named.col_name.count("b") == 0);
  CHECK(named.col_name.at("c") == 4);
  CHECK(throws<std::out_of_range>([&] { named.one_hot_encode({}, {"missing"}); }));
  std::cout << "[PASS] test_one_hot_encode\n";
}

static void test_label_encode() {
  Table t;
  t.cols = {std::vector<double>{10.0, 20.0, 10.0, 30.0},
            std::vector<std::string>{"a", "b", "a", "c"},
            std::vector<double>{5.0, 6.0, 7.0, 8.0}};
  t.label_encode({});
  CHECK(!t.is_numeric(1));

  t.label_encode({1, 0, 1});
  CHECK(t.colsize() == 3 && t.is_numeric(0) && t.is_numeric(1));
  CHECK((t.num_col(0) == std::vector<double>{0.0, 1.0, 0.0, 2.0}));
  CHECK((t.num_col(1) == std::vector<double>{0.0, 1.0, 0.0, 2.0}));
  CHECK((t.num_col(2) == std::vector<double>{5.0, 6.0, 7.0, 8.0}));

  // Mixed index + name vectors.
  Table named;
  named.cols = {std::vector<std::string>{"no", "yes", "no"},
                std::vector<std::string>{"u", "v", "u"}};
  named.col_name = {{"flag", 0}, {"tag", 1}};
  named.label_encode({1}, {"flag"});
  CHECK(named.is_numeric(0) && named.is_numeric(1));
  CHECK((named.num_col(0) == std::vector<double>{0.0, 1.0, 0.0}));
  CHECK((named.num_col(1) == std::vector<double>{0.0, 1.0, 0.0}));
  CHECK(named.col_name.at("flag") == 0 && named.col_name.at("tag") == 1);
  CHECK(throws<std::out_of_range>([&] { named.label_encode({}, {"missing"}); }));

  // OOB throws without mutating earlier valid indices.
  Table guard;
  guard.cols = {std::vector<std::string>{"a", "b"}};
  CHECK(throws<std::out_of_range>([&] { guard.label_encode({0, 2}); }));
  CHECK(!guard.is_numeric(0));

  // Zero-row typed table is a no-op for in-bounds and throws for OOB.
  Table zrows;
  zrows.cols = {std::vector<std::string>{}};
  zrows.label_encode({0});
  CHECK(zrows.colsize() == 1 && zrows.rowsize() == 0 && !zrows.is_numeric(0));
  CHECK(throws<std::out_of_range>([&] { zrows.label_encode({1}); }));
  std::cout << "[PASS] test_label_encode\n";
}

static void test_drop_cols_and_rows() {
  auto make_sample = [] {
    Table t;
    t.cols = {std::vector<double>{1.0, 2.0, 3.0, 4.0},
              std::vector<std::string>{"alpha", "beta", "gamma", "delta"},
              std::vector<double>{10.0, 20.0, 30.0, 40.0}};
    return t;
  };

  // drop_cols
  Table c = make_sample();
  c.drop_cols({});
  CHECK(c.colsize() == 3 && c.rowsize() == 4);
  c.drop_cols({2, 2, 0});
  CHECK(c.colsize() == 1 && !c.is_numeric(0));
  CHECK((c.str_col(0) == std::vector<std::string>{"alpha", "beta", "gamma", "delta"}));
  c.drop_cols({0});
  CHECK(c.colsize() == 0 && c.rowsize() == 0 && c.isEmpty());

  // Mixed index + name drop (and pre-built vectors) keep remaining col_name indices aligned.
  Table named = make_sample();
  named.col_name = {{"num1", 0}, {"word", 1}, {"num2", 2}};
  std::vector<size_t> drop_idxs{2, 0};
  std::vector<std::string> drop_names{"num1"};
  named.drop_cols(drop_idxs, drop_names);
  CHECK(named.colsize() == 1 && named.col_name.size() == 1 && named.col_name.at("word") == 0);
  CHECK(throws<std::out_of_range>([&] { named.drop_cols({}, {"nope"}); }));
  CHECK(named.colsize() == 1);

  Table cguard = make_sample();
  CHECK(throws<std::out_of_range>([&] { cguard.drop_cols({0, 3}); }));
  CHECK(cguard.colsize() == 3 && cguard.rowsize() == 4);
  Table empty;
  empty.drop_cols({});
  CHECK(throws<std::out_of_range>([&] { empty.drop_cols({0}); }));

  // drop_rows
  Table r = make_sample();
  r.drop_rows({});
  CHECK(r.colsize() == 3 && r.rowsize() == 4);
  r.drop_rows({3, 1, 3});
  CHECK(r.rowsize() == 2);
  CHECK((r.num_col(0) == std::vector<double>{1.0, 3.0}));
  CHECK((r.str_col(1) == std::vector<std::string>{"alpha", "gamma"}));
  CHECK((r.num_col(2) == std::vector<double>{10.0, 30.0}));
  r.drop_rows({0, 1});
  CHECK(r.colsize() == 3 && r.rowsize() == 0);
  CHECK(r.is_numeric(0) && !r.is_numeric(1) && r.is_numeric(2));

  Table rguard = make_sample();
  CHECK(throws<std::out_of_range>([&] { rguard.drop_rows({0, 4}); }));
  CHECK(rguard.rowsize() == 4);
  empty.drop_rows({});
  CHECK(throws<std::out_of_range>([&] { empty.drop_rows({0}); }));
  std::cout << "[PASS] test_drop_cols_and_rows\n";
}

int main() {
  test_dimensions_and_num();
  test_range_stats();
  test_split_and_scaling();
  test_train_split();
  test_head_tail();
  test_one_hot_encode();
  test_label_encode();
  test_drop_cols_and_rows();
  std::cout << "ALL Table TESTS PASSED\n";
}
