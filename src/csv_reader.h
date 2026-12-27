#pragma once
#include <algorithm>
#include <string>
#include "Table.h"
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>

class CSVReader{
    public:
    static Table* read_csv(const std::string& path,
                           const std::vector<std::string>& drop_cols = {}) {
    
       std::ifstream file(path);
        if (!file) throw std::runtime_error("cannot open " + path);

        auto data = std::make_unique<Table>();
        std::string line, cell;
        size_t line_no = 1;
        getline(file, line); // header

        std::vector<bool> skip;
        std::stringstream hs(line);
        while (getline(hs, cell, ',')) {
            if (!cell.empty() && cell.back() == '\r') cell.pop_back();
            skip.push_back(std::find(drop_cols.begin(), drop_cols.end(), cell) != drop_cols.end());
        }

        while (getline(file, line)) {
            line_no++;
            if (line.empty() || line == "\r") continue;
            std::vector<double> row;
            std::stringstream ss(line);
            size_t col = 0;
            bool skip_row = false;
            while (getline(ss, cell, ',')) {
                if (col < skip.size() && skip[col]) { col++; continue; }
                // shortcut: skips rows with blank cells; impute mean/median later to keep them.
                if (cell.empty() || cell == "\r") { skip_row = true; break; }
                try {
                    row.push_back(std::stod(cell));
                } catch (const std::exception&) {
                    throw std::runtime_error(path + ":" + std::to_string(line_no) +
                                             " col " + std::to_string(col) +
                                             ": invalid number \"" + cell + "\"");
                }
                col++;
            }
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