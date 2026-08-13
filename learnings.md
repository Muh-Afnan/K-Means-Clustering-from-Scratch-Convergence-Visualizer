# Learnings

## Key Concepts

**K-Means is unsupervised** — no labels, no ground truth. The algorithm 
discovers structure in the data purely from distances between points.

**Centroids are means, not data points** — after the first update, centroids 
float to the average position of their cluster. They're no longer actual data 
points.

**Sensitive to initialization** — random starting centroids can land in the 
same region, collapsing two clusters into one. The same data with different 
random seeds can give different results. Solutions: run multiple times, use 
K-Means++ initialization.

**Inertia always decreases or stays same** — each assignment step picks the 
nearest centroid (can't increase inertia), each update step moves centroid 
to minimize distances (can't increase inertia). K-Means always converges.

**Elbow shows optimal k** — adding more clusters always reduces inertia. The 
elbow is where the marginal benefit drops sharply — beyond that, you're 
overfitting the clusters.

**K-Means works on any numeric data** — images (pixel values), text 
(embeddings), customer data (age, income). The key requirement: a meaningful 
distance measure between data points.

## Bugs Fixed

- **`a is not list`** — checks object identity not type; always True even 
  for lists. Fixed to `isinstance(a, list)`
- **`random.randint(0, limit)`** — upper bound inclusive, causes index out 
  of range; fixed to `random.sample` which guarantees valid unique indices
- **`cent == label`** — compared centroid value to integer label index; 
  fixed to `k_idx == labels[i]` to match cluster index
- **`sum += X`** — added entire dataset instead of single point; fixed to 
  accumulate per-cluster points then compute mean
- **`_distance` returned `a-b` for scalars** — negative when a < b; fixed 
  to `abs(a - b)`

## Surprises

- K-Means on perfectly separated data converges in 2-3 iterations
- Elbow at k=3 is very clear when data has 3 natural clusters
- Empty cluster handling matters — without it, updating an empty cluster 
  causes division by zero
- 1D K-Means works identically to 2D — the distance function handles both