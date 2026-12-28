#include "../src/Table.h"
#include "../src/csv_reader.h"
#include <iostream>
#include <lapacke.h>
#include <memory>
#include <vector>

using namespace std;

int main() {
  std::unique_ptr<Table> x(CSVReader::read_csv("./demo.csv"));
  vector<double> y = x->split(static_cast<int>(x->colsize()) - 1);
  int m = static_cast<int>(x->rowsize());
  int n = static_cast<int>(x->colsize());
  int cols = n + 1; // +1 for bias column of 1.0s
  int nrhs = 1;
  int lda = m;
  int ldb = max(m, cols);

  // Column-major: column 0 is all 1.0s, columns 1..n are raw feature columns.
  vector<double> flat(static_cast<size_t>(m) * cols);
  fill_n(flat.data(), m, 1.0);
  for (int j = 0; j < n; j++) {
    const auto &col = x->num_col(static_cast<size_t>(j));
    copy_n(col.data(), m, flat.data() + static_cast<size_t>(j + 1) * m);
  }
  if (static_cast<int>(y.size()) < ldb) y.resize(static_cast<size_t>(ldb), 0.0);

  int err = LAPACKE_dgels(LAPACK_COL_MAJOR, 'N', m, cols, nrhs, flat.data(),
                          lda, y.data(), ldb);
  if (err == 0) {
    cout << "bias (w[0]): " << y[0] << "\n";
    for (int i = 1; i <= n; i++) cout << "w[" << i << "]: " << y[i] << "\n";
  } else {
    cerr << "Least squares failed with info = " << err << "\n";
  }
}
