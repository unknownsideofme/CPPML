#include "../src/Stats.h"
#include "../src/Table.h"
#include "../src/csv_reader.h"
#include <bits/stdc++.h>
#include <vector>
#include "../src/Logistic.h"
using namespace std;


int main (){
    string file_path = "../datasets/bank.csv";
    unique_ptr<Table> data(CSVReader::read_csv(file_path));

    cout<< data->colsize() ; 
    //data->head() ; 

}
