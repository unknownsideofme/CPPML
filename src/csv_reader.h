#pragma once
#include "Table.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

class CSVReader {
private:
  static constexpr double POW10[16] = {
      1e0, 1e1, 1e2,  1e3,  1e4,  1e5,  1e6,  1e7,
      1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15};

  // Fast locale-free decimal parser; falls back to std::strtod for exponents or >15 digits.
  static bool parse_double(const char *p, const char *cell_end, double &out) {
    const char *cur = p;
    while (cur < cell_end && (*cur == ' ' || *cur == '\t')) cur++;
    const char *start = cur;
    bool neg = false;
    if (cur < cell_end && (*cur == '-' || *cur == '+')) {
      neg = (*cur == '-');
      cur++;
    }
    uint64_t mantissa = 0;
    int digits = 0;
    int frac_digits = 0;
    bool seen_dot = false;
    bool fallback = false;
    while (cur < cell_end) {
      unsigned char ch = static_cast<unsigned char>(*cur);
      if (ch >= '0' && ch <= '9') {
        if (digits < 15) {
          mantissa = mantissa * 10 + (ch - '0');
          digits++;
          if (seen_dot) frac_digits++;
        } else {
          fallback = true;
          break;
        }
        cur++;
      } else if (ch == '.' && !seen_dot) {
        seen_dot = true;
        cur++;
      } else if (ch == 'e' || ch == 'E') {
        fallback = true;
        break;
      } else {
        break;
      }
    }
    if (!fallback && digits > 0) {
      while (cur < cell_end && (*cur == ' ' || *cur == '\t')) cur++;
      if (cur == cell_end) {
        double val = static_cast<double>(mantissa) / POW10[frac_digits];
        out = neg ? -val : val;
        return true;
      }
      return false;
    }
    char *parse_end = nullptr;
    double val = std::strtod(start, &parse_end);
    while (parse_end < cell_end && (*parse_end == ' ' || *parse_end == '\t'))
      parse_end++;
    if (parse_end == start || parse_end != cell_end) return false;
    out = val;
    return true;
  }

  // shortcut: strips outer quotes only; embedded delimiters/escaped "" need a quote-aware scanner.
  static void strip_quotes(const char *&p, const char *&cell_end) {
    if (cell_end - p >= 2 && *p == '"' && *(cell_end - 1) == '"') {
      p++;
      cell_end--;
    }
  }

public:
  static Table *read_csv(const std::string &path,
                         const std::vector<std::string> &drop_cols = {},
                         char delim = ',') {
    if (delim == '\n' || delim == '\r' || delim == '"' || delim == '\0')
      throw std::invalid_argument("invalid delimiter");
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec))
      throw std::runtime_error("cannot open directory " + path);
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("cannot open " + path);
    std::streamoff size = file.tellg();
    if (size < 0) throw std::runtime_error("cannot read size of " + path);
    std::string buf(static_cast<size_t>(size), '\0');
    file.seekg(0, std::ios::beg);
    if (size > 0 && !file.read(&buf[0], size))
      throw std::runtime_error("failed reading " + path);

    auto data = std::make_unique<Table>();
    if (buf.empty()) return data.release();

    const char *cur = buf.data();
    const char *end = cur + buf.size();

    // Parse header row.
    const char *line_end =
        static_cast<const char *>(std::memchr(cur, '\n', static_cast<size_t>(end - cur)));
    if (!line_end) line_end = end;
    const char *content_end =
        (line_end > cur && *(line_end - 1) == '\r') ? line_end - 1 : line_end;

    std::vector<bool> skip;
    std::vector<std::string> kept_names;
    size_t keep_cols = 0;
    if (cur < content_end) {
      for (const char *p = cur;;) {
        const char *comma = static_cast<const char *>(
            std::memchr(p, delim, static_cast<size_t>(content_end - p)));
        const char *cell_end = comma ? comma : content_end;
        const char *hp = p;
        const char *he = cell_end;
        strip_quotes(hp, he);
        std::string name(hp, static_cast<size_t>(he - hp));
        bool drop =
            std::find(drop_cols.begin(), drop_cols.end(), name) != drop_cols.end();
        skip.push_back(drop);
        if (!drop) {
          kept_names.push_back(std::move(name));
          keep_cols++;
        }
        if (!comma) break;
        p = comma + 1;
      }
    }

    cur = (line_end < end) ? line_end + 1 : end;
    size_t est_rows = static_cast<size_t>(std::count(cur, end, '\n')) + 1;
    size_t line_no = 1;

    // Columns start numeric and promote to std::string once if a non-numeric cell appears.
    std::vector<bool> is_str(keep_cols, false);
    std::vector<std::vector<double>> dcols(keep_cols);
    std::vector<std::vector<std::string>> scols(keep_cols);
    for (auto &c : dcols) c.reserve(est_rows);

    struct ParsedCell {
      bool numeric;
      double dval;
      const char *ptr;
      size_t len;
    };
    std::vector<ParsedCell> row_buf;
    row_buf.reserve(keep_cols);

    bool has_rows = false;
    size_t row_count = 0;

    while (cur < end) {
      line_no++;
      line_end = static_cast<const char *>(
          std::memchr(cur, '\n', static_cast<size_t>(end - cur)));
      if (!line_end) line_end = end;
      content_end =
          (line_end > cur && *(line_end - 1) == '\r') ? line_end - 1 : line_end;
      const char *next = (line_end < end) ? line_end + 1 : end;
      if (cur == content_end) {
        cur = next;
        continue;
      }

      row_buf.clear();
      size_t col = 0;
      bool skip_row = false;
      for (const char *p = cur;;) {
        const char *comma = static_cast<const char *>(
            std::memchr(p, delim, static_cast<size_t>(content_end - p)));
        const char *cell_end = comma ? comma : content_end;
        if (!(col < skip.size() && skip[col])) {
          const char *cp = p;
          const char *ce = cell_end;
          strip_quotes(cp, ce);
          // shortcut: skips rows with blank cells; impute mean/median later to keep them.
          const char *first_non_ws = cp;
          while (first_non_ws < ce &&
                 (*first_non_ws == ' ' || *first_non_ws == '\t'))
            first_non_ws++;
          if (first_non_ws == ce) {
            skip_row = true;
            break;
          }
          double val = 0.0;
          bool ok = parse_double(cp, ce, val);
          row_buf.push_back({ok, val, cp, static_cast<size_t>(ce - cp)});
        }
        col++;
        if (!comma) break;
        p = comma + 1;
      }
      cur = next;
      if (skip_row) continue;
      if (has_rows && row_buf.size() != keep_cols)
        throw std::runtime_error(path + ":" + std::to_string(line_no) +
                                 ": expected " + std::to_string(keep_cols) +
                                 " cols, got " + std::to_string(row_buf.size()));
      if (!has_rows && row_buf.size() != keep_cols) {
        throw std::runtime_error(path + ":" + std::to_string(line_no) +
                                 ": expected " + std::to_string(keep_cols) +
                                 " cols, got " + std::to_string(row_buf.size()));
      }
      has_rows = true;

      for (size_t j = 0; j < keep_cols; j++) {
        const auto &pc = row_buf[j];
        if (!is_str[j] && !pc.numeric) {
          is_str[j] = true;
          scols[j].reserve(est_rows);
          for (double prev : dcols[j]) scols[j].push_back(std::to_string(prev));
          std::vector<double>().swap(dcols[j]);
        }
        if (is_str[j]) {
          scols[j].emplace_back(pc.ptr, pc.len);
        } else {
          dcols[j].push_back(pc.dval);
        }
      }
      row_count++;
    }

    if (has_rows && row_count > 0) {
      data->cols.reserve(keep_cols);
      for (size_t j = 0; j < keep_cols; j++) {
        data->col_name[kept_names[j]] = j;
        if (is_str[j]) {
          data->cols.emplace_back(std::move(scols[j]));
        } else {
          data->cols.emplace_back(std::move(dcols[j]));
        }
      }
    }
    return data.release();
  }
};
