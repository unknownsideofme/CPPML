#include "../src/csv_reader.h"
#include "test_helpers.h"
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <unistd.h>

namespace fs = std::filesystem;

// RAII temp file: unique per process/test and always deleted on scope exit.
struct TempCsv {
  fs::path path;
  TempCsv(const std::string &name, const std::string &content) {
    static int counter = 0;
    path = fs::temp_directory_path() /
           ("cppml_" + std::to_string(getpid()) + "_" +
            std::to_string(++counter) + "_" + name);
    std::ofstream file(path, std::ios::binary);
    CHECK(file.good());
    file << content;
  }
  ~TempCsv() {
    std::error_code ec;
    fs::remove(path, ec);
  }
  std::string str() const { return path.string(); }
};

static void test_demo_csv() {
  std::unique_ptr<Table> t(CSVReader::read_csv("datasets/demo.csv"));
  CHECK(t->rowsize() == 100);
  CHECK(t->colsize() == 5);
  CHECK(t->num(0, 0) == 678.0 && t->num(0, 4) == 157453.85);
  CHECK(t->num(99, 0) == 779.0 && t->num(99, 4) == 178459.53);
  std::cout << "[PASS] test_demo_csv\n";
}

static void test_housing_csv() {
  std::unique_ptr<Table> dropped(CSVReader::read_csv("datasets/housing.csv", {"ocean_proximity"}));
  CHECK(dropped->rowsize() == 20433 && dropped->colsize() == 9);
  CHECK(dropped->num(0, 0) == -122.23 && dropped->num(0, 8) == 452600.0);

  std::unique_ptr<Table> mixed(CSVReader::read_csv("datasets/housing.csv"));
  CHECK(mixed->rowsize() == 20433 && mixed->colsize() == 10);
  CHECK(std::get<std::vector<std::string>>(mixed->cols[9])[0] == "NEAR BAY");
  std::cout << "[PASS] test_housing_csv\n";
}

static void test_bank_csv() {
  std::unique_ptr<Table> t(CSVReader::read_csv("datasets/bank.csv", {}, ';'));
  CHECK(t->rowsize() == 41188 && t->colsize() == 21);
  CHECK(t->is_numeric(0) && t->num(0, 0) == 56.0);
  CHECK(!t->is_numeric(1) && t->str_col(1)[0] == "housemaid");
  CHECK(!t->is_numeric(20) && t->str_col(20)[0] == "no");
  CHECK(t->col_name.size() == 21 && t->col_name.at("age") == 0 &&
        t->col_name.at("job") == 1 && t->col_name.at("y") == 20);

  std::unique_ptr<Table> dropped(CSVReader::read_csv("datasets/bank.csv", {"job", "y"}, ';'));
  CHECK(dropped->rowsize() == 41188 && dropped->colsize() == 19);
  CHECK(dropped->col_name.size() == 19 && dropped->col_name.count("job") == 0 &&
        dropped->col_name.count("y") == 0 && dropped->col_name.at("marital") == 1);
  std::cout << "[PASS] test_bank_csv\n";
}

static void test_edge_cases() {
  // CRLF line endings, blank lines, trailing space/tab, skipped blank cell, string column, no trailing newline.
  TempCsv edge("edge.csv", "a,b,label,drop\r\n1 ,2\t,ok,x\r\n\r\n3,,skip,y\r\n4,5,tag,z\r\n-2.5,1.5e3,end,w");
  std::unique_ptr<Table> t(CSVReader::read_csv(edge.str(), {"drop"}));
  CHECK(t->rowsize() == 3 && t->colsize() == 3);
  CHECK(t->num(0, 0) == 1.0 && t->num(0, 1) == 2.0 && t->str_col(2)[0] == "ok");
  CHECK(t->num(1, 0) == 4.0 && t->num(1, 1) == 5.0 && t->str_col(2)[1] == "tag");
  CHECK(t->num(2, 0) == -2.5 && t->num(2, 1) == 1500.0 && t->str_col(2)[2] == "end");

  // Blank line when column 0 is dropped must still be skipped (not fail column-count check).
  TempCsv drop0("drop0_blank.csv", "drop,a\r\nx,1\r\n\r\ny,2\r\n");
  std::unique_ptr<Table> t_drop0(CSVReader::read_csv(drop0.str(), {"drop"}));
  CHECK(t_drop0->rowsize() == 2 && t_drop0->colsize() == 1);
  CHECK(t_drop0->num(0, 0) == 1.0 && t_drop0->num(1, 0) == 2.0);

  // Unknown drop column is a safe no-op.
  TempCsv unk("unknown_drop.csv", "a,b\n1,2\n");
  std::unique_ptr<Table> t2(CSVReader::read_csv(unk.str(), {"missing_col"}));
  CHECK(t2->rowsize() == 1 && t2->colsize() == 2);

  // Empty file, header-only, and blank/whitespace-only rows.
  TempCsv empty("empty.csv", "");
  CHECK(std::unique_ptr<Table>(CSVReader::read_csv(empty.str()))->isEmpty());

  TempCsv header_only("header.csv", "a,b\n");
  std::unique_ptr<Table> tho(CSVReader::read_csv(header_only.str()));
  CHECK(tho->isEmpty() && tho->col_name.empty());

  TempCsv only_blanks("blanks.csv", "a,b\n\n\r\n1,\n,2\n1,   \n\t,2\n");
  CHECK(std::unique_ptr<Table>(CSVReader::read_csv(only_blanks.str()))->isEmpty());

  // Mid-column numeric -> string promotion + parse_double sign/whitespace/>15-digit fallback.
  TempCsv promote("promote.csv",
                  "mixed,num\n1,+42\n2, 0.1234567890123456\ntext,12345678901234567890\n");
  std::unique_ptr<Table> tp(CSVReader::read_csv(promote.str()));
  CHECK(tp->rowsize() == 3 && !tp->is_numeric(0) && tp->is_numeric(1));
  CHECK(tp->str_col(0)[0].rfind("1", 0) == 0);
  CHECK(tp->str_col(0)[1].rfind("2", 0) == 0);
  CHECK(tp->str_col(0)[2] == "text");
  CHECK(tp->num(0, 1) == 42.0);
  CHECK(approx(tp->num(1, 1), 0.1234567890123456, 1e-12));
  CHECK(approx(tp->num(2, 1), 12345678901234567890.0, 1e6));

  // Custom delimiter + quote stripping (headers, strings, quoted numbers, empty quoted cells).
  TempCsv semi("semi.csv", "\"a\";\"drop\";\"label\"\n\"1.5\";\"x\";\"ok\"\n\"2\";\"y\";\"\"\n3;\"z\";\"end\"\n");
  std::unique_ptr<Table> ts(CSVReader::read_csv(semi.str(), {"drop"}, ';'));
  CHECK(ts->rowsize() == 2 && ts->colsize() == 2);
  CHECK(ts->is_numeric(0) && ts->num(0, 0) == 1.5 && ts->num(1, 0) == 3.0);
  CHECK(!ts->is_numeric(1) && ts->str_col(1)[0] == "ok" && ts->str_col(1)[1] == "end");

  // Signed numbers (+42, -42, quoted) parse as doubles; lone/repeated signs stay strings.
  TempCsv signed_csv("signed.csv", "p,m,qp,qm,lp,lm,dbl\n+42,-42,\"+7\",\"-7\",+,-,++1\n");
  std::unique_ptr<Table> tsgn(CSVReader::read_csv(signed_csv.str()));
  CHECK(tsgn->num(0, 0) == 42.0 && tsgn->num(0, 1) == -42.0);
  CHECK(tsgn->num(0, 2) == 7.0 && tsgn->num(0, 3) == -7.0);
  CHECK(!tsgn->is_numeric(4) && tsgn->str_col(4)[0] == "+");
  CHECK(!tsgn->is_numeric(5) && tsgn->str_col(5)[0] == "-");
  CHECK(!tsgn->is_numeric(6) && tsgn->str_col(6)[0] == "++1");

  // Literal nan/inf parse as IEEE 754 doubles via std::strtod.
  TempCsv nan_inf("nan_inf.csv", "a\nnan\ninf\n-inf\n");
  std::unique_ptr<Table> tinf(CSVReader::read_csv(nan_inf.str()));
  CHECK(tinf->is_numeric(0) && std::isnan(tinf->num(0, 0)));
  CHECK(std::isinf(tinf->num(1, 0)) && tinf->num(1, 0) > 0);
  CHECK(std::isinf(tinf->num(2, 0)) && tinf->num(2, 0) < 0);

  // Duplicate header names: last column index wins in col_name.
  TempCsv dupes("dupes.csv", "a,a\n1,2\n3,4\n");
  std::unique_ptr<Table> tdupe(CSVReader::read_csv(dupes.str()));
  CHECK(tdupe->colsize() == 2 && tdupe->col_name.size() == 1 && tdupe->col_name.at("a") == 1);

  std::cout << "[PASS] test_edge_cases\n";
}

// Negative tests: bad inputs, malformed rows, and invalid numbers must not silently pass as valid numbers.
static void test_negative_cases() {
  CHECK(throws<std::runtime_error>([] {
    std::unique_ptr<Table>(CSVReader::read_csv("does_not_exist.csv"));
  }, "cannot open"));

  CHECK(throws<std::runtime_error>([] {
    std::unique_ptr<Table>(CSVReader::read_csv("src"));
  }));

  // Exact line number reported even after blank and skipped lines.
  TempCsv few("too_few.csv", "a,b\n1,2\n\n3,\n4\n");
  CHECK(throws<std::runtime_error>([&] {
    std::unique_ptr<Table>(CSVReader::read_csv(few.str()));
  }, ":5: expected 2 cols, got 1"));

  TempCsv many("too_many.csv", "a,b\n1,2\n3,4,5\n");
  CHECK(throws<std::runtime_error>([&] {
    std::unique_ptr<Table>(CSVReader::read_csv(many.str()));
  }, ":3: expected 2 cols, got 3"));

  // Numeric prefix with trailing garbage must stay a string, NOT parse as 12.0.
  TempCsv junk("junk.csv", "a,b\n12abc,3.4.5\n");
  std::unique_ptr<Table> tj(CSVReader::read_csv(junk.str()));
  CHECK(tj->str_col(0)[0] == "12abc");
  CHECK(tj->str_col(1)[0] == "3.4.5");
  CHECK(throws<std::runtime_error>([&] { (void)tj->num(0, 0); }, "r=0, c=0"));
  CHECK(throws<std::runtime_error>([&] { (void)tj->num(0, 1); }, "r=0, c=1"));

  // Trailing comma leaves a blank cell in the last column -> row is skipped.
  TempCsv trail("trailing_comma.csv", "a,b\n1,2\n3,\n");
  std::unique_ptr<Table> tt(CSVReader::read_csv(trail.str()));
  CHECK(tt->rowsize() == 1 && tt->num(0, 0) == 1.0);

  // Dropping every column produces rows of width 0 (no crash).
  TempCsv all_drop("all_drop.csv", "a,b\n1,2\n3,4\n");
  std::unique_ptr<Table> tad(CSVReader::read_csv(all_drop.str(), {"a", "b"}));
  CHECK(tad->colsize() == 0 && tad->isEmpty());

  // Invalid delimiters are rejected.
  for (char bad : {'\n', '\r', '"', '\0'}) {
    CHECK(throws<std::invalid_argument>([&] {
      std::unique_ptr<Table>(CSVReader::read_csv(all_drop.str(), {}, bad));
    }));
  }

  std::cout << "[PASS] test_negative_cases\n";
}

int main() {
  test_demo_csv();
  test_housing_csv();
  test_bank_csv();
  test_edge_cases();
  test_negative_cases();
  std::cout << "ALL CSVReader TESTS PASSED\n";
}
