#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

namespace py = pybind11;

double add(double a, double b) {
    return a + b;
}

int count_days(py::array_t<double> positions) {
    return positions.size();
}

int count_active_days(py::array_t<double> positions) {
    auto pos = positions.unchecked<1>();
    int count{0};

    for (int i{0}; i < positions.size(); ++i) {
        if (pos(i) != 0) {
            ++count;
        }
    }

    return count;
}

int count_trades(py::array_t<double> positions) {
    auto pos = positions.unchecked<1>();
    double previous{0.0};
    int count{0};
    for (int i{0}; i<positions.size(); ++i){
        if (pos(i) != previous && pos(i) != 0){
            ++count;
        }
        previous = pos(i);
    }
    return count;
} 

double total_return(py::array_t<double> returns) {
    auto ret = returns.unchecked<1>();
    double growth{1.0};
    for (int i{0}; i < returns.size(); ++i){
        growth = growth*(1+ ret(i));
    }
    return growth -1;
}

PYBIND11_MODULE(fast_metrics, m) {
    m.def("add", &add);
    m.def("count_days", &count_days);
    m.def("count_active_days", &count_active_days);
    m.def("count_trades", &count_trades);
    m.def("total_return",&total_return);
}