"""
Hierarchical clustering algorithms for Finance Intelligence.

This module provides both agglomerative (bottom-up) and divisive
(top-down) hierarchical clustering with dendrogram visualization.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import logging

from finance_intelligence.clustering.partitioning import ClusteringResult


logger = logging.getLogger(__name__)


class AgglomerativeClusterer:
    """Agglomerative (bottom-up) hierarchical clustering.
    
    Starts with each point as its own cluster and merges clusters
    based on linkage criteria until the desired number of clusters
    is reached.
    
    Example:
        >>> clusterer = AgglomerativeClusterer(n_clusters=5)
        >>> result = clusterer.fit(data)
        >>> clusterer.plot_dendrogram(data)
    """
    
    def __init__(
        self,
        n_clusters: int = 5,
        linkage_method: str = "ward",
        distance_metric: str = "euclidean",
        scale: bool = True,
    ) -> None:
        """Initialize AgglomerativeClusterer.
        
        Args:
            n_clusters: Number of clusters
            linkage_method: Linkage criterion ('ward', 'complete', 'average', 'single')
            distance_metric: Distance metric (euclidean, manhattan, cosine)
            scale: Whether to scale features
        """
        self.n_clusters = n_clusters
        self.linkage_method = linkage_method
        self.distance_metric = distance_metric
        self.scale = scale
        
        self._model: Optional[AgglomerativeClustering] = None
        self._scaler: Optional[StandardScaler] = None
        self._result: Optional[ClusteringResult] = None
        self._linkage_matrix: Optional[np.ndarray] = None
    
    def fit(
        self,
        data: Union[pd.DataFrame, np.ndarray],
    ) -> ClusteringResult:
        """Fit agglomerative clustering.
        
        Args:
            data: Input data
        
        Returns:
            ClusteringResult with labels
        """
        if isinstance(data, pd.DataFrame):
            X = data.select_dtypes(include=[np.number]).values
        else:
            X = data
        
        X = np.nan_to_num(X, nan=np.nanmean(X))
        
        if self.scale:
            self._scaler = StandardScaler()
            X = self._scaler.fit_transform(X)
        
        # Compute linkage matrix for dendrogram
        self._linkage_matrix = linkage(X, method=self.linkage_method)
        
        # Ward linkage requires euclidean distance
        if self.linkage_method == "ward":
            affinity = "euclidean"
        else:
            affinity = self.distance_metric
        
        self._model = AgglomerativeClustering(
            n_clusters=self.n_clusters,
            linkage=self.linkage_method,
            metric=affinity if self.linkage_method != "ward" else None,
        )
        labels = self._model.fit_predict(X)
        
        silhouette = None
        if self.n_clusters > 1 and len(np.unique(labels)) > 1:
            silhouette = silhouette_score(X, labels)
        
        self._result = ClusteringResult(
            labels=labels,
            n_clusters=self.n_clusters,
            silhouette=silhouette,
            metrics={"linkage_method": self.linkage_method},
        )
        
        logger.info(
            f"Agglomerative clustering completed: {self.n_clusters} clusters"
        )
        
        return self._result
    
    def plot_dendrogram(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        figsize: Tuple[int, int] = (14, 8),
        truncate_mode: str = "lastp",
        p: int = 30,
        labels: Optional[List[str]] = None,
        color_threshold: Optional[float] = None,
    ) -> plt.Figure:
        """Plot hierarchical clustering dendrogram.
        
        Args:
            data: Input data
            figsize: Figure size
            truncate_mode: Truncation mode ('lastp', 'level')
            p: Parameter for truncation
            labels: Sample labels
            color_threshold: Threshold for coloring clusters
        
        Returns:
            Matplotlib Figure
        """
        if self._linkage_matrix is None:
            # Compute linkage if not already done
            if isinstance(data, pd.DataFrame):
                X = data.select_dtypes(include=[np.number]).values
            else:
                X = data
            
            X = np.nan_to_num(X, nan=np.nanmean(X))
            
            if self.scale:
                scaler = StandardScaler()
                X = scaler.fit_transform(X)
            
            self._linkage_matrix = linkage(X, method=self.linkage_method)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        dendrogram(
            self._linkage_matrix,
            ax=ax,
            truncate_mode=truncate_mode,
            p=p,
            labels=labels,
            color_threshold=color_threshold,
            leaf_rotation=90,
            leaf_font_size=8,
        )
        
        ax.set_title(
            f"Hierarchical Clustering Dendrogram ({self.linkage_method} linkage)",
            fontweight="bold",
            fontsize=14,
        )
        ax.set_xlabel("Sample Index (or Cluster Size)")
        ax.set_ylabel("Distance")
        
        plt.tight_layout()
        return fig
    
    def plot_clusters(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        figsize: Tuple[int, int] = (12, 8),
    ) -> plt.Figure:
        """Visualize clusters in 2D using PCA.
        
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
        
        scatter = ax.scatter(
            X_2d[:, 0],
            X_2d[:, 1],
            c=self._result.labels,
            cmap="viridis",
            alpha=0.6,
            edgecolors="white",
            linewidth=0.5,
        )
        
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title(
            f"Agglomerative Clustering (n={self.n_clusters})",
            fontweight="bold",
        )
        
        plt.colorbar(scatter, ax=ax, label="Cluster")
        plt.tight_layout()
        
        return fig


class DivisiveClusterer:
    """Divisive (top-down) hierarchical clustering.
    
    Starts with all points in one cluster and recursively splits
    clusters using bisecting K-Means until the desired number of
    clusters is reached.
    """
    
    def __init__(
        self,
        n_clusters: int = 5,
        random_state: int = 42,
        scale: bool = True,
    ) -> None:
        """Initialize DivisiveClusterer.
        
        Args:
            n_clusters: Target number of clusters
            random_state: Random seed
            scale: Whether to scale features
        """
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.scale = scale
        
        self._scaler: Optional[StandardScaler] = None
        self._result: Optional[ClusteringResult] = None
    
    def fit(
        self,
        data: Union[pd.DataFrame, np.ndarray],
    ) -> ClusteringResult:
        """Fit divisive clustering using bisecting K-Means.
        
        Args:
            data: Input data
        
        Returns:
            ClusteringResult with labels
        """
        from sklearn.cluster import BisectingKMeans
        
        if isinstance(data, pd.DataFrame):
            X = data.select_dtypes(include=[np.number]).values
        else:
            X = data
        
        X = np.nan_to_num(X, nan=np.nanmean(X))
        
        if self.scale:
            self._scaler = StandardScaler()
            X = self._scaler.fit_transform(X)
        
        model = BisectingKMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
        )
        labels = model.fit_predict(X)
        
        silhouette = None
        if self.n_clusters > 1 and len(np.unique(labels)) > 1:
            silhouette = silhouette_score(X, labels)
        
        self._result = ClusteringResult(
            labels=labels,
            n_clusters=self.n_clusters,
            centers=model.cluster_centers_,
            inertia=model.inertia_,
            silhouette=silhouette,
        )
        
        logger.info(
            f"Divisive clustering completed: {self.n_clusters} clusters"
        )
        
        return self._result
    
    def plot_clusters(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        figsize: Tuple[int, int] = (12, 8),
    ) -> plt.Figure:
        """Visualize clusters in 2D.
        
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
        
        if X.shape[1] > 2:
            pca = PCA(n_components=2)
            X_2d = pca.fit_transform(X)
        else:
            X_2d = X[:, :2]
        
        fig, ax = plt.subplots(figsize=figsize)
        
        scatter = ax.scatter(
            X_2d[:, 0],
            X_2d[:, 1],
            c=self._result.labels,
            cmap="viridis",
            alpha=0.6,
            edgecolors="white",
            linewidth=0.5,
        )
        
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title(
            f"Divisive (Bisecting K-Means) Clustering (n={self.n_clusters})",
            fontweight="bold",
        )
        
        plt.colorbar(scatter, ax=ax, label="Cluster")
        plt.tight_layout()
        
        return fig
