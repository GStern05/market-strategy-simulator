#include <pybind11/pybind11.h>
double add(double a, double b){
    return a+b;
}
PYBIND11_MODULE(fast_metrics, m) {
    m.def("add", &add);
}