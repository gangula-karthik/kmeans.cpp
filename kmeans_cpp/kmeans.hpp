#ifndef KMEANS_HPP
#define KMEANS_HPP

#include <vector>
#include <iostream>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

using Point = std::vector<double>;
using Dataset = std::vector<Point>;

enum class KMeansMode
{
  BATCH,
  MINI_BATCH
};

class KMeans
{
private:
  // --- Hyperparameters ---
  int K;
  int max_iterations;
  double tolerance;

  KMeansMode mode;

  int batch_size;

  // --- Model State ---
  Dataset centroids;

  std::vector<int> global_counts;

  // helper functions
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

  int getClosestClusterIndex(const Point &p) const
  {
    double min_dist = std::numeric_limits<double>::max();
    int best_index = -1;

    for (int j = 0; j < K; ++j)
    {
      double d = getSquaredDistance(p, centroids[j]);
      if (d < min_dist)
      {
        min_dist = d;
        best_index = j;
      }
    }
    return best_index;
  }

public:
  KMeans(int k, KMeansMode m = KMeansMode::BATCH, int max_iter = 300, double tol = 1e-4, int b_size = 1024)
      : K(k), max_iterations(max_iter), tolerance(tol), mode(m), batch_size(b_size)
  {
    if (k < 1)
      throw std::invalid_argument("K must be >= 1");
    if (m == KMeansMode::MINI_BATCH && b_size < 1)
      throw std::invalid_argument("Batch size must be >= 1 for Mini-Batch");
  }

  // --- Core API ---

  void fit(const Dataset &data)
  {
    if (data.empty())
      return;

    // E-step
    initializeCentroids(data);
    size_t N = data.size();
    size_t D = data[0].size();

    if (mode == KMeansMode::MINI_BATCH)
    {
      std::random_device rd;
      std::mt19937 gen(rd());
      std::uniform_int_distribution<int> rand_idx(0, N - 1);

      global_counts.assign(K, 0);

      for (int iter = 0; iter < max_iterations; iter++)
      {
        for (int i = 0; i < batch_size; i++)
        {
          // A. Sample a random point
          int idx = rand_idx(gen);
          const Point &p = data[idx];

          // B. Find nearest centroid
          int c = getClosestClusterIndex(p);

          // C. Update Centroid (Streaming Average)
          global_counts[c]++;
          double eta = 1.0 / global_counts[c];

          for (size_t d = 0; d < D; d++)
          {
            centroids[c][d] = (1.0 - eta) * centroids[c][d] + eta * p[d];
          }
        }
      }
      return;
    }
    else
    {
      std::vector<int> assignments(N, -1);
      Dataset new_centroids_sum(K, Point(D, 0.0));
      std::vector<int> counts(K, 0);

      for (int iter = 0; iter < max_iterations; iter++)
      {
        bool changed = false;

        for (size_t i = 0; i < N; i++)
        {
          int new_cluster = getClosestClusterIndex(data[i]);

          if (assignments[i] != new_cluster)
          {
            assignments[i] = new_cluster;
            changed = true;
          }
        }

        if (!changed)
        {
          break;
        }

        // M-step
        for (auto &p : new_centroids_sum)
          std::fill(p.begin(), p.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);

        for (size_t i = 0; i < N; i++)
        {
          int cluster_id = assignments[i];

          for (size_t d = 0; d < D; d++)
          {
            new_centroids_sum[cluster_id][d] += data[i][d];
          }
          counts[cluster_id]++;
        }

        double max_change = 0.0;
        for (int k = 0; k < K; ++k)
        {
          if (counts[k] > 0)
          {
            double change = 0.0;
            for (size_t d = 0; d < D; d++)
            {
              double new_val = new_centroids_sum[k][d] / counts[k];
              double diff = new_val - centroids[k][d];
              change += diff * diff;
              centroids[k][d] = new_val;
            }
            if (change > max_change)
              max_change = change;
          }
        }

        if (max_change < tolerance * tolerance)
        {
          break;
        }
      }
    }
  }

  std::vector<int>
  predict(const Dataset &data) const
  {
    std::vector<int> labels;
    labels.reserve(data.size());

    for (const auto &point : data)
    {
      labels.push_back(getClosestClusterIndex(point));
    }

    return labels;
  }
};

#endif
