#include "src/Table.h"
#include "src/csv_reader.h"
#include <bits/stdc++.h>
#include <vector>
#include "src/Linear.h"
using namespace std;



int main() {
  try {
    cout << "Enter the path to the csv file : \n  ";
    string file_path;
    getline(cin, file_path);
    Table *data = CSVReader::read_csv(file_path, {"ocean_proximity"});
    cout << "loaded " << data->rowsize() << "x" << data->colsize() << "\n";
    data->head() ; 

    Table* train = new Table(); Table* test = new Table() ;
    data->test_train_split(train,  test, 0.2) ; 

    vector<double> y_train = train->split(train->colsize()-1);
    vector<double> y_test = test->split(test->colsize()-1);

    train->scale(); 
    Linear model ( train , y_train) ; 
    double before = model.cost(model.multiply(train), y_train); 
    model.optimise(train, y_train, 10000);
    double after = model.cost(model.multiply(train), y_train);
    assert(isfinite(after) && after < before);
    cout << fixed << setprecision(2) << "cost: " << before << " -> " << after << "\n";
    delete data; 
    delete test;

    
  } catch (const exception &e) {
    cerr << "error: " << e.what() << "\n";
    return 1;
  }

//   vector<double> y = data->split(static_cast<int>(data->colsize()) - 1);
//   data->scale();
//   Linear model(data, y);
//   double before = model.cost(model.multiply(data), y);
//   model.optimise(data, y, 1000);
//   double after = model.cost(model.multiply(data), y);
//   assert(isfinite(after) && after < before);
//   cout << fixed << setprecision(2) << "cost: " << before << " -> " << after << "\n";
//   delete data;
}