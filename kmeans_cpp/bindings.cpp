#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "kmeans.hpp"

namespace py = pybind11;

PYBIND11_MODULE(kmeans_cpp, m) {
    
    py::enum_<KMeansMode>(m, "KMeansMode")
        .value("BATCH", KMeansMode::BATCH)
        .value("MINI_BATCH", KMeansMode::MINI_BATCH)
        .export_values();

    py::class_<KMeans>(m, "KMeans")
        .def(py::init<int, KMeansMode, int, double, int>(),
             py::arg("k"), 
             py::arg("mode") = KMeansMode::BATCH, 
             py::arg("max_iter") = 300, 
             py::arg("tol") = 1e-4, 
             py::arg("b_size") = 1024)
        
        .def("fit", &KMeans::fit)
        .def("predict", &KMeans::predict)
        .def_property_readonly("centroids", &KMeans::getCentroids);
}