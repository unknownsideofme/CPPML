#pragma once
#include <cmath>
#include <cstddef>
#include <vector> 
#include <stdexcept>

template <typename T> 

class Stats{
    public: 
    static T mean ( std::vector<T> &vec){
        if (vec.empty()) throw std::invalid_argument("empty vector");
        T sum = 0 ; 
        for(auto &it: vec) sum+= it ; 
        T mean = sum / T(vec.size()) ; 

        return mean; 

    }

    static T variance( std::vector<T> &vec){
        T mean = Stats::mean(vec) ; 
        T sum = 0 ; 
        for(size_t i =0 ; i< vec.size() ; i++){
            sum+= (vec[i] - mean) * (vec[i] - mean) ; 
        }

        T var = sum / T(vec.size()) ; 
        return var ; 
    }

    static T std_deviation( std::vector<T> & vec){
        T deviation = sqrt( Stats::variance( vec )) ; 
        return deviation ; 
    }

    static void min_max_scaling ( std::vector<T> &vec){
        if (vec.empty()) return;
        T min_val = vec[0] , max_value = vec[0] ; 
        for(size_t i =1 ; i< vec.size() ; i++ ){
            if( vec[i]< min_val ){
                min_val = vec[i] ;
            }
            if( vec[i] > max_value ){
                max_value = vec[i] ;
            }
        }
        T range = max_value - min_val;
        for(size_t i = 0 ; i< vec.size(); i++){
            vec[i] = (range == T(0)) ? T(0) : (vec[i] - min_val) / range ;
        }
    }
    static void min_max_scaling(std::vector<std::vector<T>> &vec, size_t col) {
        if (vec.empty()) return;
        if (col >= vec[0].size()) throw std::out_of_range("Index out of bounds");
        size_t m = vec.size();
        T min_val = vec[0][col], max_val = vec[0][col];
        for (size_t i = 1; i < m; i++) {
            if (vec[i][col] < min_val) min_val = vec[i][col];
            if (vec[i][col] > max_val) max_val = vec[i][col];
        }
        T range = max_val - min_val;
        for (size_t i = 0; i < m; i++) {
            vec[i][col] = (range == T(0)) ? T(0) : (vec[i][col] - min_val) / range;
        }
    }

    static void std_scaling(std::vector<T> &vec) {
        if (vec.empty()) return;
        T m = mean(vec);
        T sd = std::sqrt(variance(vec));
        for (size_t i = 0; i < vec.size(); i++) {
            vec[i] = (sd == T(0)) ? T(0) : (vec[i] - m) / sd;
        }
    }
    static void std_scaling(std::vector<std::vector<T>> &vec, size_t col) {
        if (vec.empty()) return;
        if (col >= vec[0].size() || col < 0 ) throw std::out_of_range("Index out of bounds");
        size_t m = vec.size();
        T sum = T(0);
        for (size_t i = 0; i < m; i++) sum += vec[i][col];
        T mean_val = sum / T(m);
        T var = T(0);
        for (size_t i = 0; i < m; i++) {
            T d = vec[i][col] - mean_val;
            var += d * d;
        }
        T sd = std::sqrt(var / T(m));
        for (size_t i = 0; i < m; i++) {
            vec[i][col] = (sd == T(0)) ? T(0) : (vec[i][col] - mean_val) / sd;
        }
    }

     static T rmse(const std::vector<T> &y_pred, const std::vector<T> &y_true) {
        if (y_pred.empty() || y_pred.size() != y_true.size())
            throw std::invalid_argument("prediction/label mismatch");
        T sum = 0;
        for (size_t i = 0; i < y_pred.size(); i++) {
            T d = y_pred[i] - y_true[i];
            sum += d * d;
        }
        return std::sqrt(sum / T(y_pred.size())); // computes RMSE, not MSE
    }
    
    

    
};