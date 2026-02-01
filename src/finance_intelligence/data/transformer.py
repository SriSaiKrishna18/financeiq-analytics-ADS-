"""
Feature transformation utilities for Finance Intelligence.

This module provides feature engineering capabilities including
aggregations, time-based features, and derived metrics.
"""

from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import logging

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif


logger = logging.getLogger(__name__)


class FeatureTransformer:
    """Feature engineering and transformation utilities.
    
    This class provides methods for creating derived features,
    aggregations, and dimensionality reduction.
    
    Example:
        >>> transformer = FeatureTransformer()
        >>> df = transformer.add_aggregations(df, 'Category', 'Amount', ['mean', 'sum'])
        >>> df = transformer.reduce_dimensions(df, n_components=5)
    """
    
    def __init__(self) -> None:
        """Initialize the FeatureTransformer."""
        self._pca: Optional[PCA] = None
        self._feature_stats: Dict[str, Any] = {}
    
    def add_aggregations(
        self,
        data: pd.DataFrame,
        group_column: str,
        value_column: str,
        aggregations: List[str] = ["mean", "sum", "count", "std"],
        prefix: Optional[str] = None,
    ) -> pd.DataFrame:
        """Add aggregation features based on grouping.
        
        Args:
            data: Input DataFrame
            group_column: Column to group by
            value_column: Column to aggregate
            aggregations: List of aggregation functions
            prefix: Prefix for new column names
        
        Returns:
            DataFrame with added aggregation features
        """
        prefix = prefix or f"{group_column}_{value_column}"
        
        agg_dict = {}
        for agg in aggregations:
            col_name = f"{prefix}_{agg}"
            agg_dict[col_name] = data.groupby(group_column)[value_column].transform(agg)
        
        result = data.copy()
        for col_name, values in agg_dict.items():
            result[col_name] = values
        
        logger.info(f"Added {len(agg_dict)} aggregation features")
        return result
    
    def add_ratio_features(
        self,
        data: pd.DataFrame,
        numerator_col: str,
        denominator_col: str,
        name: Optional[str] = None,
    ) -> pd.DataFrame:
        """Add ratio feature between two columns.
        
        Args:
            data: Input DataFrame
            numerator_col: Column for numerator
            denominator_col: Column for denominator
            name: Name for the new ratio column
        
        Returns:
            DataFrame with added ratio feature
        """
        name = name or f"{numerator_col}_to_{denominator_col}_ratio"
        
        result = data.copy()
        # Handle division by zero
        result[name] = np.where(
            result[denominator_col] != 0,
            result[numerator_col] / result[denominator_col],
            0
        )
        
        return result
    
    def add_binned_features(
        self,
        data: pd.DataFrame,
        column: str,
        bins: Union[int, List[float]] = 5,
        labels: Optional[List[str]] = None,
        name: Optional[str] = None,
    ) -> pd.DataFrame:
        """Add binned categorical feature from numeric column.
        
        Args:
            data: Input DataFrame
            column: Numeric column to bin
            bins: Number of bins or list of bin edges
            labels: Labels for bins
            name: Name for the new binned column
        
        Returns:
            DataFrame with added binned feature
        """
        name = name or f"{column}_binned"
        
        result = data.copy()
        result[name] = pd.cut(
            result[column],
            bins=bins,
            labels=labels,
            include_lowest=True
        )
        
        return result
    
    def add_interaction_features(
        self,
        data: pd.DataFrame,
        columns: List[str],
        operation: str = "multiply",
    ) -> pd.DataFrame:
        """Add interaction features between columns.
        
        Args:
            data: Input DataFrame
            columns: List of columns to create interactions from
            operation: Interaction operation ('multiply', 'add', 'subtract')
        
        Returns:
            DataFrame with added interaction features
        """
        from itertools import combinations
        
        result = data.copy()
        
        for col1, col2 in combinations(columns, 2):
            if not (np.issubdtype(data[col1].dtype, np.number) and 
                    np.issubdtype(data[col2].dtype, np.number)):
                continue
            
            if operation == "multiply":
                result[f"{col1}_x_{col2}"] = result[col1] * result[col2]
            elif operation == "add":
                result[f"{col1}_plus_{col2}"] = result[col1] + result[col2]
            elif operation == "subtract":
                result[f"{col1}_minus_{col2}"] = result[col1] - result[col2]
        
        return result
    
    def reduce_dimensions(
        self,
        data: pd.DataFrame,
        n_components: int = 2,
        columns: Optional[List[str]] = None,
        prefix: str = "pca",
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """Reduce dimensionality using PCA.
        
        Args:
            data: Input DataFrame
            n_components: Number of principal components
            columns: Specific columns to use (None for all numeric)
            prefix: Prefix for PCA column names
        
        Returns:
            Tuple of (DataFrame with PCA features, explained variance ratios)
        """
        if columns:
            numeric_data = data[columns].select_dtypes(include=[np.number])
        else:
            numeric_data = data.select_dtypes(include=[np.number])
        
        # Handle missing values
        numeric_data = numeric_data.fillna(numeric_data.mean())
        
        # Fit PCA
        self._pca = PCA(n_components=min(n_components, len(numeric_data.columns)))
        pca_result = self._pca.fit_transform(numeric_data)
        
        # Create result DataFrame
        result = data.copy()
        for i in range(pca_result.shape[1]):
            result[f"{prefix}_{i+1}"] = pca_result[:, i]
        
        logger.info(
            f"Reduced {len(numeric_data.columns)} features to {n_components} components. "
            f"Explained variance: {self._pca.explained_variance_ratio_.sum():.2%}"
        )
        
        return result, self._pca.explained_variance_ratio_
    
    def select_k_best(
        self,
        data: pd.DataFrame,
        target: pd.Series,
        k: int = 10,
        score_func: Callable = f_classif,
    ) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """Select top K features based on statistical test.
        
        Args:
            data: Input DataFrame with features
            target: Target variable
            k: Number of features to select
            score_func: Scoring function (f_classif, mutual_info_classif)
        
        Returns:
            Tuple of (DataFrame with selected features, feature scores)
        """
        numeric_data = data.select_dtypes(include=[np.number])
        
        selector = SelectKBest(score_func=score_func, k=min(k, len(numeric_data.columns)))
        selector.fit(numeric_data.fillna(0), target)
        
        # Get feature scores
        scores = dict(zip(numeric_data.columns, selector.scores_))
        
        # Get selected features
        selected_mask = selector.get_support()
        selected_columns = numeric_data.columns[selected_mask].tolist()
        
        # Store stats
        self._feature_stats = {
            "scores": scores,
            "selected_features": selected_columns,
        }
        
        logger.info(f"Selected {len(selected_columns)} features out of {len(numeric_data.columns)}")
        
        return data[selected_columns + list(data.select_dtypes(exclude=[np.number]).columns)], scores
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance scores from last selection.
        
        Returns:
            Dictionary of feature scores
        """
        return self._feature_stats.get("scores", {})
