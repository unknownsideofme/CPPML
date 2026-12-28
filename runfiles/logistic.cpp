#include "../src/Stats.h"
#include "../src/Table.h"
#include "../src/csv_reader.h"
#include <bits/stdc++.h>
#include <vector>
#include "../src/Logistic.h"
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

    data->label_encode({} , {"job" , "marital" , "education" , "contact" , "poutcome"}) ;

    data->one_hot_encode({} , {"month"}) ; 

    Table train, test;
    data->test_train_split(&train, &test, 0.2);

    vector<double> y_train = train.split(train.colsize()-1);
    vector<double> y_test = test.split(test.colsize()-1);
    Logistic model ( &train , y_train) ; 
    model.train(&train, y_train) ; 

    vector<double>predict= model.predict(&test) ;
    
    //cout<< ""


    

}
