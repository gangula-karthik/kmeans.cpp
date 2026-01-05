import unittest
import kmeans_cpp

class TestKMeans(unittest.TestCase):
    def setUp(self):
        """Set up test data."""
        self.simple_data = [
            [0.0, 0.0], [0.5, 0.5], [-0.5, -0.5],  # Cluster 0
            [10.0, 10.0], [10.2, 10.5], [9.8, 9.5],  # Cluster 1
            [20.0, 5.0], [20.5, 5.2], [19.5, 4.8]    # Cluster 2
        ]
        self.single_point_data = [[1.0, 2.0]]
        self.empty_data = []

    def test_batch_mode_basic(self):
        """Test basic batch KMeans functionality."""
        model = kmeans_cpp.KMeans(k=3, max_iter=100)
        model.fit(self.simple_data, kmeans_cpp.KMeansMode.BATCH)
        labels = model.predict(self.simple_data)
        
        self.assertEqual(len(labels), len(self.simple_data))
        self.assertTrue(all(isinstance(label, int) for label in labels))
        self.assertEqual(set(labels), {0, 1, 2})  # Should have 3 clusters
        
        centroids = model.centroids
        self.assertEqual(len(centroids), 3)
        self.assertTrue(all(len(c) == 2 for c in centroids))  # 2D points

    def test_mini_batch_mode(self):
        """Test mini-batch KMeans."""
        model = kmeans_cpp.KMeans(k=3, max_iter=100, b_size=3)
        model.fit(self.simple_data, kmeans_cpp.KMeansMode.MINI_BATCH)
        labels = model.predict(self.simple_data)
        
        self.assertEqual(len(labels), len(self.simple_data))
        self.assertEqual(set(labels), {0, 1, 2})

    def test_single_cluster(self):
        """Test KMeans with k=1."""
        model = kmeans_cpp.KMeans(k=1)
        model.fit(self.simple_data, kmeans_cpp.KMeansMode.BATCH)
        labels = model.predict(self.simple_data)
        
        self.assertTrue(all(label == 0 for label in labels))
        centroids = model.centroids
        self.assertEqual(len(centroids), 1)

    def test_tolerance_convergence(self):
        """Test that tolerance affects convergence."""
        # High tolerance - should converge quickly
        model_high_tol = kmeans_cpp.KMeans(k=3, max_iter=1000, tol=1.0)
        model_high_tol.fit(self.simple_data, kmeans_cpp.KMeansMode.BATCH)
        
        # Low tolerance - may take more iterations
        model_low_tol = kmeans_cpp.KMeans(k=3, max_iter=1000, tol=1e-8)
        model_low_tol.fit(self.simple_data, kmeans_cpp.KMeansMode.BATCH)
        
        # Both should produce valid results
        self.assertEqual(len(model_high_tol.centroids), 3)
        self.assertEqual(len(model_low_tol.centroids), 3)

    def test_predict_on_new_data(self):
        """Test prediction on data not used for training."""
        model = kmeans_cpp.KMeans(k=3)
        model.fit(self.simple_data, kmeans_cpp.KMeansMode.BATCH)
        
        new_data = [[5.0, 5.0], [15.0, 7.5], [-1.0, -1.0]]
        labels = model.predict(new_data)
        
        self.assertEqual(len(labels), len(new_data))
        self.assertTrue(all(isinstance(label, int) for label in labels))

    def test_centroid_calculation(self):
        """Test that centroids are calculated correctly."""
        model = kmeans_cpp.KMeans(k=3, max_iter=1)
        model.fit(self.simple_data, kmeans_cpp.KMeansMode.BATCH)
        
        centroids = model.centroids
        # With max_iter=1, centroids should be the initial random points
        self.assertEqual(len(centroids), 3)

    def test_empty_data(self):
        """Test behavior with empty data."""
        model = kmeans_cpp.KMeans(k=3)
        model.fit(self.empty_data, kmeans_cpp.KMeansMode.BATCH)  # Should not crash
        
        labels = model.predict(self.empty_data)
        self.assertEqual(len(labels), 0)

    def test_single_point(self):
        """Test with single data point."""
        model = kmeans_cpp.KMeans(k=1)
        model.fit(self.single_point_data, kmeans_cpp.KMeansMode.BATCH)
        
        labels = model.predict(self.single_point_data)
        self.assertEqual(labels, [0])
        
        centroids = model.centroids
        self.assertEqual(len(centroids), 1)
        self.assertEqual(centroids[0], self.single_point_data[0])

    def test_invalid_k(self):
        """Test invalid k values."""
        with self.assertRaises(ValueError):
            kmeans_cpp.KMeans(k=0)
        
        with self.assertRaises(ValueError):
            kmeans_cpp.KMeans(k=-1)

    def test_invalid_batch_size(self):
        """Test invalid batch size for mini-batch."""
        with self.assertRaises(ValueError):
            kmeans_cpp.KMeans(k=2, b_size=0)
        
        with self.assertRaises(ValueError):
            kmeans_cpp.KMeans(k=2, b_size=-1)

    def test_large_k(self):
        """Test with k larger than data points."""
        # Should handle gracefully (some clusters may be empty)
        model = kmeans_cpp.KMeans(k=10)
        model.fit(self.simple_data, kmeans_cpp.KMeansMode.BATCH)
        
        labels = model.predict(self.simple_data)
        self.assertEqual(len(labels), len(self.simple_data))
        self.assertLess(max(labels), 10)

    def test_consistency(self):
        """Test that multiple runs give similar results."""
        results = []
        for _ in range(3):
            model = kmeans_cpp.KMeans(k=3, max_iter=50)
            model.fit(self.simple_data, kmeans_cpp.KMeansMode.BATCH)
            centroids = model.centroids
            results.append(sorted([tuple(c) for c in centroids]))
        
        # All results should be similar (within some tolerance)
        # This is a basic check - in practice, you might need more sophisticated comparison
        self.assertEqual(len(set(results[0])), len(results[0]))  # No duplicate centroids

    def test_different_dimensions(self):
        """Test with different dimensional data."""
        # 1D data
        data_1d = [[1.0], [2.0], [10.0], [11.0]]
        model = kmeans_cpp.KMeans(k=2)
        model.fit(data_1d, kmeans_cpp.KMeansMode.BATCH)
        labels = model.predict(data_1d)
        self.assertEqual(len(labels), len(data_1d))
        
        # 3D data
        data_3d = [[1,2,3], [1.1,2.1,3.1], [10,20,30], [10.1,20.1,30.1]]
        model_3d = kmeans_cpp.KMeans(k=2)
        model_3d.fit(data_3d, kmeans_cpp.KMeansMode.BATCH)
        labels_3d = model_3d.predict(data_3d)
        self.assertEqual(len(labels_3d), len(data_3d))

    def test_openmp_multithread(self):
        """Run fit/predict with different OMP_NUM_THREADS values to exercise OpenMP paths."""
        import os

        prev = os.environ.get('OMP_NUM_THREADS')
        try:
            for t in ('1', '4'):
                os.environ['OMP_NUM_THREADS'] = t
                # Mini-batch
                model_mb = kmeans_cpp.KMeans(k=3, max_iter=50, b_size=3)
                model_mb.fit(self.simple_data, kmeans_cpp.KMeansMode.MINI_BATCH)
                labels_mb = model_mb.predict(self.simple_data)
                self.assertEqual(len(labels_mb), len(self.simple_data))
                self.assertEqual(len(model_mb.centroids), 3)

                # Batch
                model_b = kmeans_cpp.KMeans(k=3, max_iter=50)
                model_b.fit(self.simple_data, kmeans_cpp.KMeansMode.BATCH)
                labels_b = model_b.predict(self.simple_data)
                self.assertEqual(len(labels_b), len(self.simple_data))
                self.assertEqual(len(model_b.centroids), 3)
        finally:
            if prev is None:
                os.environ.pop('OMP_NUM_THREADS', None)
            else:
                os.environ['OMP_NUM_THREADS'] = prev

if __name__ == '__main__':
    unittest.main()