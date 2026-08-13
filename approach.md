# Approach

## Core Algorithm
Initialize k centroids by randomly sampling k points from X
Assign each point to nearest centroid (Euclidean distance)
Recompute each centroid as mean of assigned points
Repeat 2-3 until centroids stop moving (< tolerance) or max_iters reached

## Distance

Euclidean distance — works for both 1D scalars and multi-dimensional vectors:

1D: |a - b|
nD: sqrt(Σ(ai - bi)²)


## Centroid Initialization

`random.sample(range(len(X)), k)` — samples k unique indices. Guarantees no 
duplicate centroids at start, which would collapse two clusters into one.

## Convergence Check

After each update, compare old and new centroids:

if all distances(old[i], new[i]) < tolerance: stop


Early stopping prevents unnecessary iterations once centroids stabilize.

## Empty Cluster Handling

If a cluster loses all its points after assignment, keep the old centroid 
rather than crashing. This maintains k clusters throughout training.

## Inertia

Sum of squared distances from each point to its assigned centroid:

inertia = Σ distance(X[i], centroid[label[i]])²


Lower inertia = tighter clusters. Tracked at every iteration to visualize 
convergence speed.

## Three Visualizations

**`plot_clusters`** — scatter plot colored by cluster label with centroid 
markers (X). Shows the final cluster assignments.

**`plot_convergence`** — inertia over iterations. Should drop steeply then 
flatten as centroids stabilize.

**`plot_elbow`** — runs K-Means for k=1 to max_k, plots final inertia vs k. 
The elbow point — where inertia stops dropping sharply — suggests the optimal 
number of clusters.