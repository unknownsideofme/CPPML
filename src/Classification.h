#pragma once
#include <cmath>
#include <cstddef>
#include <vector> 
#include <stdexcept>
#include <string>


class Classification {
    int tp = 0;
    int tn = 0;
    int fp = 0;
    int fn = 0;
    public: 
    Classification(const std::vector<double>& y_true, const std::vector<double>& y_pred){
        calculate(y_true, y_pred);
    }
    double accuracy() const {
        int total = tp + tn + fp + fn;
        return total == 0 ? 0.0 : static_cast<double>(tp + tn) / total;
    }

    double precision() const {
        int denom = tp + fp;
        return denom == 0 ? 0.0 : static_cast<double>(tp) / denom;
    }

    double recall() const {
        int denom = tp + fn;
        return denom == 0 ? 0.0 : static_cast<double>(tp) / denom;
    }

    double f1_score() const {
        double p = precision();
        double r = recall();
        return (p + r) == 0.0 ? 0.0 : 2.0 * (p * r) / (p + r);
    }

    void calculate(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
        if (y_true.size() != y_pred.size())
            throw std::invalid_argument("prediction/label size mismatch");
        tp = tn = fp = fn = 0;
        for (size_t i = 0; i < y_true.size(); i++) {
            if (y_true[i] == 1 && y_pred[i] == 1) {
                tp++;
            } else if (y_true[i] == 0 && y_pred[i] == 0) {
                tn++;
            } else if (y_true[i] == 1 && y_pred[i] == 0) {
                fn++;
            } else if (y_true[i] == 0 && y_pred[i] == 1) {
                fp++;
            } else {
                throw std::invalid_argument("labels must be 0 or 1 at i=" + std::to_string(i));
            }
        }
    }
    std::vector<double> scores() const {
        return {this->accuracy(), this->precision(), this->recall(), this->f1_score()};
    }
};