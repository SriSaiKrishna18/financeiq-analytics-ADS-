"""
Density-based clustering algorithms for Finance Intelligence.

This module provides DBSCAN and related density-based clustering
algorithms for finding clusters of arbitrary shape.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score
import logging

from finance_intelligence.clustering.partitioning import ClusteringResult


logger = logging.getLogger(__name__)


class DBSCANClusterer:
    """DBSCAN (Density-Based Spatial Clustering of Applications with Noise).
    
    Finds core samples of high density and expands clusters from them.
    Good for datasets with clusters of similar density and for
    identifying outliers (noise points).
    
    Example:
        >>> clusterer = DBSCANClusterer(eps=0.5, min_samples=5)
        >>> result = clusterer.fit(data)
        >>> print(f"Found {result.n_clusters} clusters and {result.metrics['n_noise']} noise points")
    """
    
    def __init__(
        self,
        eps: float = 0.5,
        min_samples: int = 5,
        metric: str = "euclidean",
        scale: bool = True,
    ) -> None:
        """Initialize DBSCANClusterer.
        
        Args:
            eps: Maximum distance between two samples to be neighbors
            min_samples: Minimum samples in a neighborhood for a core point
            metric: Distance metric
            scale: Whether to scale features before clustering
        """
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric
        self.scale = scale
        
        self._model: Optional[DBSCAN] = None
        self._scaler: Optional[StandardScaler] = None
        self._result: Optional[ClusteringResult] = None
    
    def fit(
        self,
        data: Union[pd.DataFrame, np.ndarray],
    ) -> ClusteringResult:
        """Fit DBSCAN clustering.
        
        Args:
            data: Input data
        
        Returns:
            ClusteringResult with labels (noise points labeled as -1)
        """
        if isinstance(data, pd.DataFrame):
            X = data.select_dtypes(include=[np.number]).values
        else:
            X = data
        
        X = np.nan_to_num(X, nan=np.nanmean(X))
        
        if self.scale:
            self._scaler = StandardScaler()
            X = self._scaler.fit_transform(X)
        
        self._model = DBSCAN(
            eps=self.eps,
            min_samples=self.min_samples,
            metric=self.metric,
        )
        labels = self._model.fit_predict(X)
        
        # Count clusters (excluding noise which is -1)
        unique_labels = set(labels)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        n_noise = list(labels).count(-1)
        
        # Compute silhouette score (excluding noise)
        silhouette = None
        if n_clusters > 1:
            mask = labels != -1
            if mask.sum() > 1:
                try:
                    silhouette = silhouette_score(X[mask], labels[mask])
                except ValueError:
                    pass
        
        self._result = ClusteringResult(
            labels=labels,
            n_clusters=n_clusters,
            silhouette=silhouette,
            metrics={
                "n_noise": n_noise,
                "noise_ratio": n_noise / len(labels),
                "eps": self.eps,
                "min_samples": self.min_samples,
            },
        )
        
        logger.info(
            f"DBSCAN clustering completed: {n_clusters} clusters, "
            f"{n_noise} noise points ({n_noise/len(labels):.1%})"
        )
        
        return self._result
    
    def plot_k_distance(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        k: Optional[int] = None,
        figsize: Tuple[int, int] = (12, 6),
    ) -> plt.Figure:
        """Plot k-distance graph to help choose eps parameter.
        
        The "elbow" in the graph suggests a good epsilon value.
        
        Args:
            data: Input data
            k: Number of neighbors (default: min_samples)
            figsize: Figure size
        
        Returns:
            Matplotlib Figure
        """
        if isinstance(data, pd.DataFrame):
            X = data.select_dtypes(include=[np.number]).values
        else:
            X = data
        
        X = np.nan_to_num(X, nan=0)
        
        if self.scale:
            scaler = StandardScaler()
            X = scaler.fit_transform(X)
        
        k = k or self.min_samples
        
        # Compute k-nearest neighbors
        neighbors = NearestNeighbors(n_neighbors=k)
        neighbors.fit(X)
        distances, _ = neighbors.kneighbors(X)
        
        # Get distances to k-th neighbor and sort
        k_distances = distances[:, k - 1]
        k_distances_sorted = np.sort(k_distances)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        ax.plot(range(len(k_distances_sorted)), k_distances_sorted, "b-", linewidth=1)
        ax.set_xlabel("Points (sorted by distance)")
        ax.set_ylabel(f"Distance to {k}-th Neighbor")
        ax.set_title(
            f"K-Distance Graph (k={k})\nLook for the 'elbow' to choose eps",
            fontweight="bold",
        )
        ax.grid(True, alpha=0.3)
        
        # Add reference line at current eps
        ax.axhline(
            y=self.eps,
            color="red",
            linestyle="--",
            label=f"Current eps={self.eps}",
        )
        ax.legend()
        
        plt.tight_layout()
        return fig
    
    def plot_clusters(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        figsize: Tuple[int, int] = (12, 8),
    ) -> plt.Figure:
        """Visualize DBSCAN clusters in 2D.
        
        Args:
            data: Input data
            figsize: Figure size
        
        Returns:
            Matplotlib Figure
        """
        if self._result is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if isinstance(data, pd.DataFrame):
            X = data.select_dtypes(include=[np.number]).values
        else:
            X = data
        
        X = np.nan_to_num(X, nan=0)
        
        # Reduce to 2D
        if X.shape[1] > 2:
            pca = PCA(n_components=2)
            X_2d = pca.fit_transform(X)
        else:
            X_2d = X[:, :2]
        
        fig, ax = plt.subplots(figsize=figsize)
        
        labels = self._result.labels
        unique_labels = set(labels)
        
        # Create color map (noise points in black)
        colors = plt.cm.viridis(np.linspace(0, 1, len(unique_labels)))
        
        for k, col in zip(sorted(unique_labels), colors):
            if k == -1:
                # Black for noise
                col = "black"
                alpha = 0.3
                label = "Noise"
            else:
                alpha = 0.6
                label = f"Cluster {k}"
            
            class_mask = labels == k
            ax.scatter(
                X_2d[class_mask, 0],
                X_2d[class_mask, 1],
                c=[col],
                alpha=alpha,
                edgecolors="white",
                linewidth=0.5,
                label=label,
            )
        
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title(
            f"DBSCAN Clustering (eps={self.eps}, min_samples={self.min_samples})",
            fontweight="bold",
        )
        
        # Limit legend entries if too many clusters
        if len(unique_labels) <= 10:
            ax.legend()
        
        plt.tight_layout()
        return fig
    
    def get_core_samples(self) -> np.ndarray:
        """Get indices of core samples.
        
        Returns:
            Array of core sample indices
        """
        if self._model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        return self._model.core_sample_indices_
    
    def find_optimal_eps(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        eps_range: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """Find optimal eps by testing multiple values.
        
        Args:
            data: Input data
            eps_range: List of eps values to test
        
        Returns:
            Dictionary with results for each eps value
        """
        if eps_range is None:
            eps_range = [0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0]
        
        if isinstance(data, pd.DataFrame):
            X = data.select_dtypes(include=[np.number]).values
        else:
            X = data
        
        X = np.nan_to_num(X, nan=0)
        
        if self.scale:
            scaler = StandardScaler()
            X = scaler.fit_transform(X)
        
        results = {}
        
        for eps in eps_range:
            dbscan = DBSCAN(eps=eps, min_samples=self.min_samples)
            labels = dbscan.fit_predict(X)
            
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            n_noise = list(labels).count(-1)
            
            silhouette = None
            if n_clusters > 1:
                mask = labels != -1
                if mask.sum() > 1:
                    try:
                        silhouette = silhouette_score(X[mask], labels[mask])
                    except ValueError:
                        pass
            
            results[eps] = {
                "n_clusters": n_clusters,
                "n_noise": n_noise,
                "noise_ratio": n_noise / len(labels),
                "silhouette": silhouette,
            }
        
        return results
