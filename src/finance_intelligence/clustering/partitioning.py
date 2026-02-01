"""
Partitioning clustering algorithms for Finance Intelligence.

This module provides partitioning-based clustering algorithms including
K-Means and K-Medoids with visualization and evaluation utilities.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

import logging


logger = logging.getLogger(__name__)


@dataclass
class ClusteringResult:
    """Container for clustering results.
    
    Attributes:
        labels: Cluster labels for each sample
        n_clusters: Number of clusters
        centers: Cluster centers (if applicable)
        inertia: Sum of squared distances (for K-Means)
        silhouette: Silhouette score
        metrics: Additional evaluation metrics
    """
    labels: np.ndarray
    n_clusters: int
    centers: Optional[np.ndarray] = None
    inertia: Optional[float] = None
    silhouette: Optional[float] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    
    def summary(self) -> Dict[str, Any]:
        """Get a summary of clustering results."""
        return {
            "n_clusters": self.n_clusters,
            "samples_per_cluster": dict(zip(*np.unique(self.labels, return_counts=True))),
            "silhouette_score": self.silhouette,
            "inertia": self.inertia,
        }


class KMeansClusterer:
    """K-Means clustering with visualization and evaluation.
    
    Provides K-Means clustering with elbow method visualization,
    silhouette analysis, and cluster profiling.
    
    Example:
        >>> clusterer = KMeansClusterer(n_clusters=5)
        >>> result = clusterer.fit(data)
        >>> clusterer.plot_clusters(data)
        >>> clusterer.plot_elbow(data, k_range=range(2, 11))
    """
    
    def __init__(
        self,
        n_clusters: int = 5,
        random_state: int = 42,
        max_iter: int = 300,
        n_init: int = 10,
        scale: bool = True,
    ) -> None:
        """Initialize KMeansClusterer.
        
        Args:
            n_clusters: Number of clusters
            random_state: Random seed for reproducibility
            max_iter: Maximum iterations
            n_init: Number of initializations
            scale: Whether to scale features before clustering
        """
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.max_iter = max_iter
        self.n_init = n_init
        self.scale = scale
        
        self._model: Optional[KMeans] = None
        self._scaler: Optional[StandardScaler] = None
        self._result: Optional[ClusteringResult] = None
    
    def fit(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        columns: Optional[List[str]] = None,
    ) -> ClusteringResult:
        """Fit K-Means clustering.
        
        Args:
            data: Input data (DataFrame or array)
            columns: Specific columns to use (for DataFrame)
        
        Returns:
            ClusteringResult with labels and metrics
        """
        # Prepare data
        if isinstance(data, pd.DataFrame):
            if columns:
                X = data[columns].select_dtypes(include=[np.number]).values
            else:
                X = data.select_dtypes(include=[np.number]).values
        else:
            X = data
        
        # Handle missing values
        X = np.nan_to_num(X, nan=np.nanmean(X))
        
        # Scale if requested
        if self.scale:
            self._scaler = StandardScaler()
            X_scaled = self._scaler.fit_transform(X)
        else:
            X_scaled = X
        
        # Fit K-Means
        self._model = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            max_iter=self.max_iter,
            n_init=self.n_init,
        )
        labels = self._model.fit_predict(X_scaled)
        
        # Compute silhouette score
        silhouette = None
        if self.n_clusters > 1:
            silhouette = silhouette_score(X_scaled, labels)
        
        self._result = ClusteringResult(
            labels=labels,
            n_clusters=self.n_clusters,
            centers=self._model.cluster_centers_,
            inertia=self._model.inertia_,
            silhouette=silhouette,
        )
        
        logger.info(
            f"K-Means clustering completed: {self.n_clusters} clusters, "
            f"silhouette={silhouette:.3f}" if silhouette else ""
        )
        
        return self._result
    
    def predict(self, data: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Predict cluster labels for new data.
        
        Args:
            data: Input data
        
        Returns:
            Cluster labels
        """
        if self._model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if isinstance(data, pd.DataFrame):
            X = data.select_dtypes(include=[np.number]).values
        else:
            X = data
        
        X = np.nan_to_num(X, nan=0)
        
        if self._scaler:
            X = self._scaler.transform(X)
        
        return self._model.predict(X)
    
    def plot_elbow(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        k_range: range = range(2, 11),
        figsize: Tuple[int, int] = (12, 5),
    ) -> plt.Figure:
        """Plot elbow curve for determining optimal K.
        
        Args:
            data: Input data
            k_range: Range of K values to test
            figsize: Figure size
        
        Returns:
            Matplotlib Figure
        """
        if isinstance(data, pd.DataFrame):
            X = data.select_dtypes(include=[np.number]).values
        else:
            X = data
        
        X = np.nan_to_num(X, nan=np.nanmean(X))
        
        if self.scale:
            scaler = StandardScaler()
            X = scaler.fit_transform(X)
        
        inertias = []
        silhouettes = []
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            kmeans.fit(X)
            inertias.append(kmeans.inertia_)
            if k > 1:
                silhouettes.append(silhouette_score(X, kmeans.labels_))
            else:
                silhouettes.append(0)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Elbow curve
        ax1.plot(list(k_range), inertias, "bo-", linewidth=2, markersize=8)
        ax1.set_xlabel("Number of Clusters (K)")
        ax1.set_ylabel("Inertia")
        ax1.set_title("Elbow Method", fontweight="bold")
        ax1.grid(True, alpha=0.3)
        
        # Silhouette scores
        ax2.plot(list(k_range), silhouettes, "go-", linewidth=2, markersize=8)
        ax2.set_xlabel("Number of Clusters (K)")
        ax2.set_ylabel("Silhouette Score")
        ax2.set_title("Silhouette Analysis", fontweight="bold")
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_clusters(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        figsize: Tuple[int, int] = (12, 8),
        use_pca: bool = True,
    ) -> plt.Figure:
        """Visualize clusters in 2D.
        
        Args:
            data: Input data
            figsize: Figure size
            use_pca: Use PCA for dimensionality reduction
        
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
        
        # Reduce to 2D if needed
        if X.shape[1] > 2 and use_pca:
            pca = PCA(n_components=2)
            X_2d = pca.fit_transform(X)
            xlabel, ylabel = "PC1", "PC2"
        else:
            X_2d = X[:, :2]
            xlabel, ylabel = "Feature 1", "Feature 2"
        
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
        
        # Plot centers
        if self._result.centers is not None and use_pca:
            centers_2d = pca.transform(self._result.centers)
            ax.scatter(
                centers_2d[:, 0],
                centers_2d[:, 1],
                c="red",
                marker="X",
                s=200,
                edgecolors="black",
                linewidth=2,
                label="Centroids",
            )
        
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f"K-Means Clustering (K={self.n_clusters})", fontweight="bold")
        
        plt.colorbar(scatter, ax=ax, label="Cluster")
        ax.legend()
        
        plt.tight_layout()
        return fig
    
    def get_cluster_profile(
        self,
        data: pd.DataFrame,
    ) -> pd.DataFrame:
        """Get cluster profiles with feature means.
        
        Args:
            data: Original DataFrame
        
        Returns:
            DataFrame with cluster profiles
        """
        if self._result is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        data_with_clusters = data.copy()
        data_with_clusters["cluster"] = self._result.labels
        
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        profile = data_with_clusters.groupby("cluster")[numeric_cols].mean()
        
        return profile


class KMedoidsClusterer:
    """K-Medoids (PAM) clustering algorithm.
    
    Uses actual data points as cluster centers (medoids), making it
    more robust to outliers than K-Means.
    """
    
    def __init__(
        self,
        n_clusters: int = 5,
        random_state: int = 42,
        max_iter: int = 300,
        scale: bool = True,
    ) -> None:
        """Initialize KMedoidsClusterer.
        
        Args:
            n_clusters: Number of clusters
            random_state: Random seed
            max_iter: Maximum iterations
            scale: Whether to scale features
        """
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.max_iter = max_iter
        self.scale = scale
        
        self._model = None
        self._scaler: Optional[StandardScaler] = None
        self._result: Optional[ClusteringResult] = None
    
    def fit(
        self,
        data: Union[pd.DataFrame, np.ndarray],
    ) -> ClusteringResult:
        """Fit K-Medoids clustering.
        
        Args:
            data: Input data
        
        Returns:
            ClusteringResult with labels
        """
        try:
            from sklearn_extra.cluster import KMedoids
        except ImportError:
            logger.warning(
                "sklearn_extra not installed. Install with: pip install scikit-learn-extra"
            )
            # Fall back to K-Means
            logger.info("Falling back to K-Means clustering")
            kmeans = KMeansClusterer(
                n_clusters=self.n_clusters,
                random_state=self.random_state,
                scale=self.scale,
            )
            return kmeans.fit(data)
        
        if isinstance(data, pd.DataFrame):
            X = data.select_dtypes(include=[np.number]).values
        else:
            X = data
        
        X = np.nan_to_num(X, nan=np.nanmean(X))
        
        if self.scale:
            self._scaler = StandardScaler()
            X = self._scaler.fit_transform(X)
        
        self._model = KMedoids(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            max_iter=self.max_iter,
        )
        labels = self._model.fit_predict(X)
        
        silhouette = None
        if self.n_clusters > 1:
            silhouette = silhouette_score(X, labels)
        
        self._result = ClusteringResult(
            labels=labels,
            n_clusters=self.n_clusters,
            centers=self._model.cluster_centers_,
            inertia=self._model.inertia_,
            silhouette=silhouette,
        )
        
        return self._result
