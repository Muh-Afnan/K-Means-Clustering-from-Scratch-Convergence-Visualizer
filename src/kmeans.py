import random
class KMeans:
    def __init__(self, k, max_iters=100, tolerance=1e-6):
        self.k = k
        self.max_iters = max_iters
        self.tolerance = tolerance
        self.centroids = None
    
    def fit(self, X) -> None: ...
    
    def predict(self, X) -> list[int]: ...  # returns cluster assignments
    
    def _init_centroids(self, X) -> list:
        indices = random.sample(range(len(X)), self.k)
        self.centroids = [X[i] for i in indices]
        return self.centroids
    
    def _assign_clusters(self, X) -> list[int]:
        labels = []
        for point in X:
            distances = [self._distance(point,centriod) for centriod in self.centroids]
            labels.append(distances.index(min(distances)))
        return labels

    def _update_centroids(self, X, labels) -> list:
        
    
    def _distance(self, a:list[int | float], b:list[int | float]) -> float:
        return sum((a_i-b_i)**2 for a_i,b_i in zip(a,b))**0.5