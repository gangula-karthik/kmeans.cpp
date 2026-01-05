#include "kmeans.hpp"
#include <vector>
#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#else
static inline int omp_get_thread_num() { return 0; }
#endif

class KMeansCPU : public KMeans
{
private:
    std::vector<int> global_counts;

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
    KMeansCPU(int k, int max_iter = 300, double tol = 1e-4, int b_size = 1024)
        : KMeans(k, max_iter, tol, b_size) {}

    void fit(const Dataset &data, KMeansMode mode) override
    {
        if (data.empty())
            return;

        initializeCentroids(data);
        size_t N = data.size();
        size_t D = data[0].size();

        if (mode == KMeansMode::MINI_BATCH)
        {
            global_counts.assign(K, 0);

            #pragma omp parallel
            {
                std::random_device rd;
                std::mt19937 local_gen(rd() + omp_get_thread_num());
                std::uniform_int_distribution<int> rand_idx(0, N - 1);

                for (int iter = 0; iter < max_iterations; iter++)
                {
                    #pragma omp for
                    for (int i = 0; i < batch_size; i++)
                    {
                        int idx = rand_idx(local_gen);
                        const Point &p = data[idx];

                        int c = getClosestClusterIndex(p);

                        #pragma omp critical
                        {
                            global_counts[c]++;
                            double eta = 1.0 / global_counts[c];

                            for (size_t d = 0; d < D; d++)
                            {
                                centroids[c][d] = (1.0 - eta) * centroids[c][d] + eta * p[d];
                            }
                        }
                    }
                }
            }
        }
        else
        {
            std::vector<int> assignments(N, -1);
            Dataset new_centroids_sum(K, Point(D, 0.0));
            std::vector<int> counts(K, 0);

            for (int iter = 0; iter < max_iterations; iter++)
            {
                bool changed = false;

                #pragma omp parallel for reduction(|| : changed)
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

                #pragma omp parallel for
                for (size_t i = 0; i < N; i++)
                {
                    int cluster_id = assignments[i];

                    for (size_t d = 0; d < D; d++)
                    {
                        #pragma omp atomic
                        new_centroids_sum[cluster_id][d] += data[i][d];
                    }
                    #pragma omp atomic
                    counts[cluster_id]++;
                }

                // Update centroids and check tolerance
                double max_change = 0.0;

                #pragma omp parallel for reduction(max:max_change)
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

    std::vector<int> predict(const Dataset &data) const override
    {
        std::vector<int> labels(data.size());

        #pragma omp parallel for
        for (size_t i = 0; i < data.size(); i++)
        {
            labels[i] = getClosestClusterIndex(data[i]);
        }

        return labels;
    }
};
