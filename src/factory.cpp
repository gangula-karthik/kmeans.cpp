#include "kmeans.hpp"

// Include the concrete implementations
#include "kmeans_cpu.cpp"  // Note: In a real project, this would be a header, but for simplicity
// #include "kmeans_cuda.cu"  // CUDA file, handled separately in CMake

std::unique_ptr<KMeans> createKMeans(int k, KMeansBackend backend, int max_iter, double tol, int b_size)
{
    switch (backend)
    {
    case KMeansBackend::CPU:
        return std::make_unique<KMeansCPU>(k, max_iter, tol, b_size);
    case KMeansBackend::GPU:
        // TODO: Uncomment when CUDA implementation is ready
        // return std::make_unique<KMeansGPU>(k, max_iter, tol, b_size);
        throw std::runtime_error("GPU backend not yet implemented");
    default:
        throw std::invalid_argument("Unknown backend");
    }
}
