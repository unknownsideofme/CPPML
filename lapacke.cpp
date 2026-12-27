#include <lapacke.h> 
#include <bits/stdc++.h>
#include <vector>
#include "src/csv_reader.h"
#include "src/Table.h"
using namespace std ; 


int main (){
    std::unique_ptr<Table> x(CSVReader::read_csv("./demo.csv"));
    vector<double> y = x->split(static_cast<int>(x->colsize()) - 1);
    int m = static_cast<int>(x->rowsize()); // no of datapoints to fit
    int n = static_cast<int>(x->colsize()); // no of features
    int cols = n + 1;                       // +1 for bias column of 1.0s
    int nrhs = 1;
    int lda = cols;
    int ldb = 1;

    vector<double> flat(static_cast<size_t>(m) * cols);
    for (int i = 0; i < m; i++) {
        flat[static_cast<size_t>(i) * cols] = 1.0;
        for (int j = 0; j < n; j++)
            flat[static_cast<size_t>(i) * cols + j + 1] = x->num(i, j);
    }
    if (static_cast<int>(y.size()) < cols) y.resize(cols, 0.0);

    int err = LAPACKE_dgels(LAPACK_ROW_MAJOR, 'N', m, cols, nrhs, flat.data(), lda, y.data(), ldb);

    if (err == 0) {
        std::cout << "bias (w[0]): " << y[0] << "\n";
        for (int i = 1; i <= n; i++) {
            std::cout << "w[" << i << "]: " << y[i] << "\n";
        }
    } else {
        std::cerr << "Least squares failed with info = " << err << "\n";
    }
}