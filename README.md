# Day 19 — K-Means Clustering from Scratch + Convergence Visualizer

K-Means clustering built from scratch. Groups data into k clusters without 
labels. Tracks convergence via inertia and includes the elbow method for 
choosing optimal k.

## What It Does

- Random centroid initialization with no duplicates
- Iterative assignment and update until convergence
- Inertia tracking at every iteration
- Works for 1D scalars and multi-dimensional vectors
- Three visualizations: clusters, convergence, elbow

## Project Structure
day-19-kmeans-clustering/
├── src/
│ ├── kmeans.py # KMeans class
│ └── visualizer.py # Three visualization functions
├── tests/
│ └── test.py # 8 tests
├── demo.py
├── problem_statement.md
├── approach.md
├── learnings.md
└── README.md


## Quick Start

```bash
python demo.py
```

## Core Class

```python
from src.kmeans import KMeans

X = [[1,2],[1,3],[2,2],[8,8],[9,8],[8,9]]
km = KMeans(k=2, max_iters=100, tolerance=1e-6)
labels = km.fit(X)

print(labels)           # [0,0,0,1,1,1] or similar
print(km.centroids)     # [[~1.67, ~2.33], [~8.33, ~8.33]]
print(km.predict([[2,2],[9,9]]))  # [0, 1]
```

## Tests

```bash
python -m pytest tests/test.py
```

8 passed in 0.06s


| Test | What It Verifies |
|---|---|
| `test_correct_number_of_clusters` | Labels contain exactly k unique values |
| `test_predict_returns_valid_labels` | All predictions in range(k) |
| `test_inertia_decreases` | Inertia history is non-increasing |
| `test_centroids_count` | len(centroids) == k |
| `test_distance_1d` | distance(3, 1) = 2 |
| `test_distance_2d` | distance([0,0],[3,4]) = 5 |
| `test_fit_returns_labels` | fit returns list of ints |
| `test_empty_cluster_handled` | No crash when cluster gets no points |

## Math

**Assignment:**

label(x) = argmin_k distance(x, centroid_k)


**Update:**

centroid_k = mean of all x where label(x) == k


**Inertia:**

inertia = Σ distance(x_i, centroid_{label(x_i)})²


**Convergence:**

stop when: max(distance(old_centroid_k, new_centroid_k)) < tolerance


## Key Insight

K-Means is sensitive to initialization — two centroids can start in the same 
cluster, leaving another uncovered. The algorithm converges but to a suboptimal 
solution. Running multiple times with different seeds and picking the lowest 
inertia is the practical fix. KMeans++ initialization (Day 21) solves this 
more elegantly.

## Dependencies

- `random` — centroid initialization
- `matplotlib` — visualizations only
- No numpy, no sklearn