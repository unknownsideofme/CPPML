#include "../src/csv_reader.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace fs = std::filesystem;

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
  std::unique_ptr<Table> t(CSVReader::read_csv("demo.csv"));
  CHECK(t->rowsize() == 100);
  CHECK(t->colsize() == 5);
  CHECK(t->num(0, 0) == 678.0 && t->num(0, 4) == 157453.85);
  CHECK(t->num(99, 0) == 779.0 && t->num(99, 4) == 178459.53);
  std::cout << "[PASS] test_demo_csv\n";
}

static void test_housing_csv() {
  std::unique_ptr<Table> dropped(CSVReader::read_csv("housing.csv", {"ocean_proximity"}));
  CHECK(dropped->rowsize() == 20433 && dropped->colsize() == 9);
  CHECK(dropped->num(0, 0) == -122.23 && dropped->num(0, 8) == 452600.0);

  std::unique_ptr<Table> mixed(CSVReader::read_csv("housing.csv"));
  CHECK(mixed->rowsize() == 20433 && mixed->colsize() == 10);
  CHECK(std::get<std::string>(mixed->table[0][9]) == "NEAR BAY");
  std::cout << "[PASS] test_housing_csv\n";
}

static void test_edge_cases() {
  // CRLF line endings, blank lines, trailing space/tab, skipped blank cell, string cell, no trailing newline.
  TempCsv edge("edge.csv", "a,b,drop\r\n1 ,2\t,x\r\n\r\n3,,y\r\n4,tag,z\r\n-2.5,1.5e3,w");
  std::unique_ptr<Table> t(CSVReader::read_csv(edge.str(), {"drop"}));
  CHECK(t->rowsize() == 3 && t->colsize() == 2);
  CHECK(t->num(0, 0) == 1.0 && t->num(0, 1) == 2.0);
  CHECK(t->num(1, 0) == 4.0 && std::get<std::string>(t->table[1][1]) == "tag");
  CHECK(t->num(2, 0) == -2.5 && t->num(2, 1) == 1500.0);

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
  CHECK(std::unique_ptr<Table>(CSVReader::read_csv(header_only.str()))->isEmpty());

  TempCsv only_blanks("blanks.csv", "a,b\n\n\r\n1,\n,2\n1,   \n\t,2\n");
  CHECK(std::unique_ptr<Table>(CSVReader::read_csv(only_blanks.str()))->isEmpty());

  std::cout << "[PASS] test_edge_cases\n";
}

// Negative tests: bad inputs, malformed rows, and invalid numbers must not silently pass as valid numbers.
static void test_negative_cases() {
  CHECK(throws<std::runtime_error>([] {
    std::unique_ptr<Table>(CSVReader::read_csv("does_not_exist.csv"));
  }, "cannot open"));

  CHECK(throws<std::runtime_error>([] {
    std::unique_ptr<Table>(CSVReader::read_csv("src"));
  }, "failed reading"));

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
  CHECK(std::get<std::string>(tj->table[0][0]) == "12abc");
  CHECK(std::get<std::string>(tj->table[0][1]) == "3.4.5");
  CHECK(throws<std::runtime_error>([&] { (void)tj->num(0, 0); }, "r=0, c=0"));
  CHECK(throws<std::runtime_error>([&] { (void)tj->num(0, 1); }, "r=0, c=1"));

  // Trailing comma leaves a blank cell in the last column -> row is skipped.
  TempCsv trail("trailing_comma.csv", "a,b\n1,2\n3,\n");
  std::unique_ptr<Table> tt(CSVReader::read_csv(trail.str()));
  CHECK(tt->rowsize() == 1 && tt->num(0, 0) == 1.0);

  // Dropping every column produces rows of width 0 (no crash).
  TempCsv all_drop("all_drop.csv", "a,b\n1,2\n3,4\n");
  std::unique_ptr<Table> tad(CSVReader::read_csv(all_drop.str(), {"a", "b"}));
  CHECK(tad->rowsize() == 2 && tad->colsize() == 0);

  std::cout << "[PASS] test_negative_cases\n";
}

int main() {
  test_demo_csv();
  test_housing_csv();
  test_edge_cases();
  test_negative_cases();
  std::cout << "ALL CSVReader TESTS PASSED\n";
}
