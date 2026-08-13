import random
from src.kmeans import KMeans
from src.visualizer import plot_clusters, plot_convergence, plot_elbow
import matplotlib.pyplot as plt

random.seed(42)

# --- 1D clustering ---
print("=== 1D Clustering ===")
X1 = [1, 2, 3, 10, 11, 12, 50, 51, 52]
km1 = KMeans(k=3, max_iters=100)
labels1 = km1.fit(X1)
print(f"  Labels:    {labels1}")
print(f"  Centroids: {[round(c, 2) for c in km1.centroids]}")
print(f"  Iterations: {len(km1.inertia_history)}")

# --- 2D clustering ---
print("\n=== 2D Clustering ===")
X2 = [
    [1,2],[1,3],[2,2],
    [8,8],[9,8],[8,9],
    [50,-50],[51,-51],[49,-50]
]
km2 = KMeans(k=3, max_iters=100)
labels2 = km2.fit(X2)
print(f"  Labels:    {labels2}")
print(f"  Centroids: {[[round(v,2) for v in c] for c in km2.centroids]}")
print(f"  Iterations: {len(km2.inertia_history)}")

plot_clusters(X2, labels2, km2.centroids)
plot_convergence(km2.inertia_history)
plot_elbow(X2, max_k=6)

# --- Predict new points ---
print("\n=== Predictions ===")
new_points = [[2,2], [9,9], [50,-50]]
preds = km2.predict(new_points)
print(f"  New points: {new_points}")
print(f"  Assigned:   {preds}")

plt.show()