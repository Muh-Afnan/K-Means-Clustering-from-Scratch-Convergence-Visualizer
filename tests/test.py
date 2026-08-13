import random

from src.kmeans import KMeans


def test_correct_number_of_clusters():
	random.seed(42)
	X = [1, 2, 3, 10, 11, 12]
	kmeans = KMeans(k=2, max_iters=50)

	labels = kmeans.fit(X)

	assert len(set(labels)) == 2


def test_predict_returns_valid_labels():
	random.seed(42)
	X_train = [1, 2, 3, 10, 11, 12]
	X_test = [0, 4, 9, 15]
	kmeans = KMeans(k=2, max_iters=50)
	kmeans.fit(X_train)

	preds = kmeans.predict(X_test)

	assert all(0 <= label < kmeans.k for label in preds)


def test_inertia_decreases():
	random.seed(7)
	X = [1, 2, 3, 10, 11, 12]
	kmeans = KMeans(k=2, max_iters=50)
	kmeans.fit(X)

	assert all(
		kmeans.inertia_history[i] >= kmeans.inertia_history[i + 1]
		for i in range(len(kmeans.inertia_history) - 1)
	)


def test_centroids_count():
	random.seed(10)
	X = [[1, 1], [1, 2], [8, 8], [9, 9]]
	kmeans = KMeans(k=2, max_iters=50)
	kmeans.fit(X)

	assert len(kmeans.centroids) == 2


def test_distance_1d():
	kmeans = KMeans(k=1)

	assert kmeans._distance(3, 1) == 2


def test_distance_2d():
	kmeans = KMeans(k=1)

	assert kmeans._distance([0, 0], [3, 4]) == 5


def test_fit_returns_labels():
	random.seed(21)
	X = [1, 2, 3, 10, 11, 12]
	kmeans = KMeans(k=2, max_iters=50)

	labels = kmeans.fit(X)

	assert isinstance(labels, list)
	assert all(isinstance(label, int) for label in labels)


def test_empty_cluster_handled():
	kmeans = KMeans(k=2)
	X = [0, 10]
	labels = [0, 0]
	kmeans.centroids = [0, 100]

	updated = kmeans._update_centroids(X, labels)

	assert updated[1] == 100