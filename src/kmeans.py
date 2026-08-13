import random
class KMeans:
    def __init__(self, k, max_iters=100, tolerance=1e-6):
        self.k = k
        self.max_iters = max_iters
        self.tolerance = tolerance
        self.centroids = None
    
    def fit(self, X) -> list:
        self._init_centroids(X)
        self.inertia_history = []
        
        for _ in range(self.max_iters):
            labels = self._assign_clusters(X)
            old_centroids = self.centroids[:]
            self._update_centroids(X=X, labels=labels)
            
            inertia = sum(
                self._distance(X[i], self.centroids[labels[i]])**2
                for i in range(len(X))
            )
            self.inertia_history.append(inertia)
            
            # check convergence
            if all(self._distance(old_centroids[i], self.centroids[i]) < self.tolerance 
                for i in range(self.k)):
                break
        
        return labels
    
    def predict(self, X) -> list[int]:
        return self._assign_clusters(X)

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
        new_centriods = []
        for k_idx in range(self.k):
            cluster_points = [X[i] for i in range(len(X)) if labels[i] == k_idx]
            if len(cluster_points)==0:
                new_centriods.append(self.centroids[k_idx])
            else:
                if isinstance(cluster_points[0],list):
                    dims = len(cluster_points[0])  
                    mean = [sum(p[d] for p in cluster_points)/len(cluster_points) for d in range(dims)]
                else:
                    mean = sum(cluster_points) / len(cluster_points)
                new_centriods.append(mean)
        self.centroids = new_centriods
        return self.centroids

    def _distance(self, a, b) -> float:
        if isinstance(a, list):
            return sum((ai - bi)**2 for ai, bi in zip(a, b)) ** 0.5
        return abs(a - b)

if __name__ == "__main__":
    X = [[1,2],[3,4],[5,96],[7,8],[9,10],[-9,10],[11,-88],[55,-999]]
    k = KMeans(k=2, max_iters=20)
    cent = k._init_centroids(X)
    print(cent)
    labels = k._assign_clusters(X)
    print(labels)
    new_centriods = k.fit(X)
    print(new_centriods)
    Y = [[-3,4],[5,-96],[7,8]]
    print(k.predict(Y))
