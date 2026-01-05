#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "kmeans.hpp"

namespace py = pybind11;

class PyKMeans {
private:
    std::unique_ptr<KMeans> kmeans;

public:
    PyKMeans(int k, KMeansBackend backend = KMeansBackend::CPU,
             int max_iter = 300, double tol = 1e-4, int b_size = 1024) {
        kmeans = createKMeans(k, backend, max_iter, tol, b_size);
    }

    void fit(const Dataset& data, KMeansMode mode = KMeansMode::BATCH) {
        kmeans->fit(data, mode);
    }

    std::vector<int> predict(const Dataset& data) const {
        return kmeans->predict(data);
    }

    Dataset centroids() const {
        return kmeans->getCentroids();
    }
};

PYBIND11_MODULE(kmeans_cpp, m) {
    py::enum_<KMeansMode>(m, "KMeansMode")
        .value("BATCH", KMeansMode::BATCH)
        .value("MINI_BATCH", KMeansMode::MINI_BATCH)
        .export_values();

    py::enum_<KMeansBackend>(m, "KMeansBackend")
        .value("CPU", KMeansBackend::CPU)
        .value("GPU", KMeansBackend::GPU)
        .export_values();

    py::class_<PyKMeans>(m, "KMeans")
        .def(py::init<int, KMeansBackend, int, double, int>(),
             py::arg("k"),
             py::arg("backend") = KMeansBackend::CPU,
             py::arg("max_iter") = 300,
             py::arg("tol") = 1e-4,
             py::arg("b_size") = 1024)

        .def("fit", &PyKMeans::fit)
        .def("predict", &PyKMeans::predict)
        .def_property_readonly("centroids", &PyKMeans::centroids);
}