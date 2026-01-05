#!/usr/bin/env python3
"""
Benchmark script to measure KMeans speedup from multithreading.
Runs fit() with different OMP_NUM_THREADS values and graphs results.
"""
import os
import time
import subprocess
import sys
import kmeans_cpp
import numpy as np

# Generate a larger synthetic dataset for better benchmarking
def generate_dataset(n_samples=50000, n_features=20, n_clusters=10):
    """Generate synthetic clustered data."""
    np.random.seed(42)
    data = []
    for _ in range(n_clusters):
        center = np.random.randn(n_features) * 10
        cluster = center + np.random.randn(n_samples // n_clusters, n_features) * 0.5
        data.extend(cluster.tolist())
    return data[:n_samples]

def benchmark_fit(data, mode, num_threads, k=10, max_iter=20):
    """Run fit() with given thread count and return execution time (seconds)."""
    prev = os.environ.get('OMP_NUM_THREADS')
    try:
        os.environ['OMP_NUM_THREADS'] = str(num_threads)
        model = kmeans_cpp.KMeans(k=k, max_iter=max_iter)
        
        start = time.perf_counter()
        model.fit(data, mode)
        elapsed = time.perf_counter() - start
        
        return elapsed
    finally:
        if prev is None:
            os.environ.pop('OMP_NUM_THREADS', None)
        else:
            os.environ['OMP_NUM_THREADS'] = prev

def main():
    print("Generating synthetic dataset (500k samples, 20 features)...")
    data = generate_dataset(n_samples=500000, n_features=20, n_clusters=10)
    
    thread_counts = [1, 2, 4, 8]
    modes = [kmeans_cpp.KMeansMode.BATCH, kmeans_cpp.KMeansMode.MINI_BATCH]
    mode_names = ['BATCH', 'MINI_BATCH']
    
    results = {name: [] for name in mode_names}
    
    for mode, mode_name in zip(modes, mode_names):
        print(f"\nBenchmarking {mode_name} mode...")
        times = []
        
        for num_threads in thread_counts:
            print(f"  OMP_NUM_THREADS={num_threads}...", end=' ', flush=True)
            elapsed = benchmark_fit(data, mode, num_threads, k=10, max_iter=50)
            times.append(elapsed)
            print(f"{elapsed:.3f}s")
        
        results[mode_name] = times
    
    # Compute speedups relative to single thread
    print("\n" + "="*60)
    print("SPEEDUP RESULTS (relative to single thread)")
    print("="*60)
    
    for mode_name in mode_names:
        baseline = results[mode_name][0]
        print(f"\n{mode_name} mode (baseline = {baseline:.3f}s):")
        for threads, elapsed in zip(thread_counts, results[mode_name]):
            speedup = baseline / elapsed
            print(f"  {threads} threads: {elapsed:.3f}s ({speedup:.2f}x speedup)")
    
    # Generate graph
    try:
        import matplotlib.pyplot as plt
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Absolute times
        for mode_name in mode_names:
            ax1.plot(thread_counts, results[mode_name], marker='o', label=mode_name)
        ax1.set_xlabel('Number of Threads')
        ax1.set_ylabel('Execution Time (seconds)')
        ax1.set_title('KMeans fit() Execution Time vs Thread Count')
        ax1.set_xticks(thread_counts)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Speedup relative to single thread
        for mode_name in mode_names:
            baseline = results[mode_name][0]
            speedups = [baseline / t for t in results[mode_name]]
            ax2.plot(thread_counts, speedups, marker='o', label=mode_name)
        ax2.plot(thread_counts, thread_counts, 'k--', alpha=0.5, label='Ideal (linear)')
        ax2.set_xlabel('Number of Threads')
        ax2.set_ylabel('Speedup')
        ax2.set_title('KMeans fit() Speedup vs Single Thread')
        ax2.set_xticks(thread_counts)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        graph_file = 'tests/benchmark_multithread_results.png'
        plt.tight_layout()
        plt.savefig(graph_file, dpi=100)
        print(f"\n✓ Graph saved to {graph_file}")
        
    except ImportError:
        print("\n⚠ matplotlib not available; skipping graph generation")
        print("  Install: pip install matplotlib")

if __name__ == '__main__':
    main()
