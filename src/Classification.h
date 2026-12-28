#pragma once
#include <cmath>
#include <cstddef>
#include <vector> 
#include <stdexcept>


class Classification {
    int tp = 0;
    int tn = 0;
    int fp = 0;
    int fn = 0;
    public: 

    double accuracy(){
        double ans = (tp+tn) / (tp+tn+fp+fn) ; 
        return  ans;
    }

    double precision(){
        double ans = tp / (tp+fp) ; 
        return  ans;
    }

    double recall(){
        double ans = tp / (tp+fn) ; 
        return  ans;
    }

    double f1_score(){
        double ans = 2 * (precision() * recall()) / (precision() + recall()) ; 
        return  ans;
    }

    void calculate(const std::vector<double>& y_true, const std::vector<double>& y_pred ){
        
        for (size_t i = 0; i < y_true.size(); i++) {
            if (y_true[i] == 1 && y_pred[i] == 1) {
                tp++;
            } else if (y_true[i] == 0 && y_pred[i] == 0) {
                tn++;
            } else if (y_true[i] == 1 && y_pred[i] == 0) {
                fn++;
            } else if (y_true[i] == 0 && y_pred[i] == 1) {
                fp++;
            }
        }
    }
    std::vector<double> scores(){
        return {this->accuracy(), this->precision(), this->recall(), this->f1_score()};
    }
};