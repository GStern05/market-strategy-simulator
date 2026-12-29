#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

namespace py = pybind11;

double add(double a, double b) {
    return a + b;
}

int count_days(py::array_t<double> positions) {
    return positions.size();
}

PYBIND11_MODULE(fast_metrics, m) {
    m.def("add", &add);
    m.def("count_days", &count_days);
}