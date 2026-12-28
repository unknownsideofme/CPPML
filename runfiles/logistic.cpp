#include "../src/Table.h"
#include "../src/csv_reader.h"
#include <bits/stdc++.h>
#include <vector>
#include "../src/Logistic.h"
#include "../src/Classification.h"
using namespace std;


int main (){
    string file_path = "../datasets/bank.csv";
    unique_ptr<Table> data(CSVReader::read_csv(
        file_path,
        {"day_of_week", "emp.var.rate", "cons.price.idx", "cons.conf.idx",
         "euribor3m", "nr.employed"},
        ';'));

    cout << data->colsize() << '\n';
    //data->head() ; 

    data->label_encode({}, {"loan", "housing", "default", "y"});

    data->one_hot_encode({}, {"job", "marital", "education", "contact", "month", "poutcome"});

    Table train, test;
    data->test_train_split(&train, &test, 0.2);

    vector<double> y_train = train.split(train.colsize() - 1);
    vector<double> y_test = test.split(test.colsize() - 1);
    auto scaler = train.scale();
    test.apply_scale(scaler);
    Logistic model(&train, y_train);
    model.train(&train, y_train);

    vector<double> predict = model.predict(&test);
    Classification validator(y_test, predict);
    vector<double> scores = validator.scores();

    cout << fixed << setprecision(4)
         << "accuracy:  " << scores[0] << '\n'
         << "precision: " << scores[1] << '\n'
         << "recall:    " << scores[2] << '\n'
         << "f1 score:  " << scores[3] << '\n';
}
