#pragma once
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "Table.h"

class CSVReader{
    public:
    static Table* read_csv(const std::string& path,
                           const std::vector<std::string>& drop_cols = {}) {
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

        const char* cur = buf.data();
        const char* end = cur + buf.size();

        // Parse header row.
        const char* line_end = static_cast<const char*>(std::memchr(cur, '\n', end - cur));
        if (!line_end) line_end = end;
        const char* content_end = (line_end > cur && *(line_end - 1) == '\r') ? line_end - 1 : line_end;

        std::vector<bool> skip;
        size_t keep_cols = 0;
        if (cur < content_end) {
            for (const char* p = cur; ; ) {
                const char* comma = static_cast<const char*>(std::memchr(p, ',', content_end - p));
                const char* cell_end = comma ? comma : content_end;
                std::string name(p, cell_end - p);
                bool drop = std::find(drop_cols.begin(), drop_cols.end(), name) != drop_cols.end();
                skip.push_back(drop);
                if (!drop) keep_cols++;
                if (!comma) break;
                p = comma + 1;
            }
        }

        cur = (line_end < end) ? line_end + 1 : end;
        data->table.reserve(static_cast<size_t>(std::count(cur, end, '\n')) + 1);
        size_t line_no = 1;

        while (cur < end) {
            line_no++;
            line_end = static_cast<const char*>(std::memchr(cur, '\n', end - cur));
            if (!line_end) line_end = end;
            content_end = (line_end > cur && *(line_end - 1) == '\r') ? line_end - 1 : line_end;
            const char* next = (line_end < end) ? line_end + 1 : end;
            if (cur == content_end) { cur = next; continue; }

            std::vector<Cell> row;
            row.reserve(keep_cols);
            size_t col = 0;
            bool skip_row = false;
            for (const char* p = cur; ; ) {
                const char* comma = static_cast<const char*>(std::memchr(p, ',', content_end - p));
                const char* cell_end = comma ? comma : content_end;
                if (!(col < skip.size() && skip[col])) {
                    // shortcut: skips rows with blank cells; impute mean/median later to keep them.
                    const char* first_non_ws = p;
                    while (first_non_ws < cell_end && (*first_non_ws == ' ' || *first_non_ws == '\t'))
                        first_non_ws++;
                    if (first_non_ws == cell_end) { skip_row = true; break; }
                    char* parse_end = nullptr;
                    double val = std::strtod(p, &parse_end);
                    while (parse_end < cell_end && (*parse_end == ' ' || *parse_end == '\t'))
                        parse_end++;
                    if (parse_end == p || parse_end != cell_end) {
                        row.emplace_back(std::string(p, cell_end - p));
                    } else {
                        row.emplace_back(val);
                    }
                }
                col++;
                if (!comma) break;
                p = comma + 1;
            }
            cur = next;
            if (skip_row) continue;
            if (!data->isEmpty() && row.size() != data->colsize())
                throw std::runtime_error(path + ":" + std::to_string(line_no) +
                                         ": expected " + std::to_string(data->colsize()) +
                                         " cols, got " + std::to_string(row.size()));
            data->table.push_back(std::move(row));
        }
        return data.release();
    }
};