from __future__ import annotations
from collections.abc import Sequence
import matplotlib.pyplot as plt
from src.kmeans import KMeans


def _is_vector(value) -> bool:
	return isinstance(value, (list, tuple))


def plot_clusters(X, labels, centroids):
	"""Plot clustered samples and centroid locations.

	Supports 1D and 2D+ inputs. For inputs with more than 2 dimensions,
	only the first two dimensions are displayed.
	"""
	if not X:
		raise ValueError("X must contain at least one data point")
	if len(X) != len(labels):
		raise ValueError("labels length must match X length")

	fig, ax = plt.subplots(figsize=(8, 6))

	if _is_vector(X[0]):
		x_coords = [p[0] for p in X]
		y_coords = [p[1] if len(p) > 1 else 0.0 for p in X]
	else:
		x_coords = list(X)
		y_coords = [0.0] * len(X)

	scatter = ax.scatter(x_coords, y_coords, c=labels, cmap="tab10", alpha=0.75, s=40)

	if centroids:
		if _is_vector(centroids[0]):
			c_x = [c[0] for c in centroids]
			c_y = [c[1] if len(c) > 1 else 0.0 for c in centroids]
		else:
			c_x = list(centroids)
			c_y = [0.0] * len(centroids)

		ax.scatter(
			c_x,
			c_y,
			marker="X",
			s=220,
			c="black",
			edgecolors="white",
			linewidths=1.0,
			label="Centroids",
		)

	ax.set_title("K-Means Cluster Assignments")
	ax.set_xlabel("Feature 1")
	ax.set_ylabel("Feature 2")
	ax.grid(alpha=0.2)
	if centroids:
		ax.legend()
	fig.colorbar(scatter, ax=ax, label="Cluster")
	fig.tight_layout()
	return fig, ax


def plot_convergence(inertia_history):
	"""Plot inertia over iterations to visualize convergence."""
	if not inertia_history:
		raise ValueError("inertia_history must contain at least one value")

	iterations = list(range(1, len(inertia_history) + 1))
	fig, ax = plt.subplots(figsize=(8, 5))
	ax.plot(iterations, inertia_history, marker="o", linewidth=2)
	ax.set_title("K-Means Convergence")
	ax.set_xlabel("Iteration")
	ax.set_ylabel("Inertia (Sum of Squared Distances)")
	ax.grid(alpha=0.3)
	fig.tight_layout()
	return fig, ax


def plot_elbow(X, max_k=10):
	"""Run K-Means for k=1..max_k and plot inertia to help pick k."""
	if not X:
		raise ValueError("X must contain at least one data point")
	if max_k < 1:
		raise ValueError("max_k must be >= 1")

	upper_k = min(max_k, len(X))
	ks: Sequence[int] = list(range(1, upper_k + 1))
	inertias = []

	for k in ks:
		model = KMeans(k=k)
		model.fit(X)
		if not getattr(model, "inertia_history", None):
			labels = model.predict(X)
			inertia = sum(model._distance(X[i], model.centroids[labels[i]]) ** 2 for i in range(len(X)))
		else:
			inertia = model.inertia_history[-1]
		inertias.append(inertia)

	fig, ax = plt.subplots(figsize=(8, 5))
	ax.plot(ks, inertias, marker="o", linewidth=2)
	ax.set_title("Elbow Method for Optimal k")
	ax.set_xlabel("Number of Clusters (k)")
	ax.set_ylabel("Inertia")
	ax.set_xticks(list(ks))
	ax.grid(alpha=0.3)
	fig.tight_layout()
	return fig, ax, list(ks), inertias

if __name__ == "__main__":
    X= [[1,2],[1,3],[2,2],[8,8],[9,8],[8,9],[50,-50],[51,-51],[49,-50]]
    k=KMeans(k=3, max_iters=100)
    k.fit(X)
    labels = k.predict(X)
    plot_clusters(X, labels, k.centroids)
    plot_convergence(k.inertia_history)
    plot_elbow(X, max_k=6)
    plt.show()