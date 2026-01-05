#ifndef KMEANS_HPP
#define KMEANS_HPP

#include <vector>
#include <iostream>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <memory>

using Point = std::vector<double>;
using Dataset = std::vector<Point>;

enum class KMeansBackend
{
  CPU,
  GPU
};

enum class KMeansMode
{
  BATCH,
  MINI_BATCH
};

class KMeans
{
protected:
  // --- Hyperparameters ---
  int K;
  int max_iterations;
  double tolerance;
  int batch_size;

  // --- Model State ---
  Dataset centroids;

  // Helper functions
  double getSquaredDistance(const Point &p1, const Point &p2) const
  {
    double sum = 0.0;
    for (size_t i = 0; i < p1.size(); ++i)
    {
      double dist = (p2[i] - p1[i]);
      sum += dist * dist;
    }
    return sum;
  }

  void initializeCentroids(const Dataset &data)
  {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<int> distribution(0, data.size() - 1);

    centroids.clear();
    centroids.reserve(K);

    for (int i = 0; i < K; ++i)
    {
      int random_idx = distribution(gen);
      centroids.push_back(data[random_idx]);
    }
  }

public:
  KMeans(int k, int max_iter = 300, double tol = 1e-4, int b_size = 1024)
      : K(k), max_iterations(max_iter), tolerance(tol), batch_size(b_size)
  {
    if (k < 1)
      throw std::invalid_argument("K must be >= 1");
    if (b_size < 1)
      throw std::invalid_argument("Batch size must be >= 1");
  }

  virtual ~KMeans() = default;

  // Pure virtual methods
  virtual void fit(const Dataset &data, KMeansMode mode) = 0;
  virtual std::vector<int> predict(const Dataset &data) const = 0;

  // Getters
  Dataset getCentroids() const { return centroids; }
};

// Factory function
std::unique_ptr<KMeans> createKMeans(int k, KMeansBackend backend = KMeansBackend::CPU,
                                     int max_iter = 300, double tol = 1e-4, int b_size = 1024);

#endif
