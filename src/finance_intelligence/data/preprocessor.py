"""
Data preprocessing utilities for Finance Intelligence.

This module provides comprehensive preprocessing capabilities including
normalization, encoding, and missing value handling.
"""

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Dict, List, Optional, Union
import logging

import numpy as np
import pandas as pd
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    LabelEncoder as SklearnLabelEncoder,
    OneHotEncoder as SklearnOneHotEncoder,
)


logger = logging.getLogger(__name__)


class NormalizationMethod(str, Enum):
    """Available normalization methods."""
    ZSCORE = "zscore"
    MINMAX = "minmax"
    DECIMAL = "decimal"
    ROBUST = "robust"


class EncodingMethod(str, Enum):
    """Available encoding methods for categorical variables."""
    LABEL = "label"
    ONEHOT = "onehot"
    FREQUENCY = "frequency"


class BaseTransformer(ABC):
    """Abstract base class for data transformers."""
    
    @abstractmethod
    def fit(self, data: pd.DataFrame) -> "BaseTransformer":
        """Fit the transformer to data."""
        pass
    
    @abstractmethod
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform the data."""
        pass
    
    def fit_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(data).transform(data)


class Normalizer(BaseTransformer):
    """Normalize numerical features using various methods.
    
    Supports Z-score, Min-Max, Decimal scaling, and Robust normalization.
    
    Example:
        >>> normalizer = Normalizer(method=NormalizationMethod.ZSCORE)
        >>> df_normalized = normalizer.fit_transform(df)
        
        >>> # Apply to specific columns only
        >>> normalizer = Normalizer(columns=['Amount', 'Balance'])
        >>> df_normalized = normalizer.fit_transform(df)
    """
    
    def __init__(
        self,
        method: NormalizationMethod = NormalizationMethod.ZSCORE,
        columns: Optional[List[str]] = None,
    ) -> None:
        """Initialize the Normalizer.
        
        Args:
            method: Normalization method to use
            columns: Specific columns to normalize (None for all numeric)
        """
        self.method = method
        self.columns = columns
        self._scalers: Dict[str, Any] = {}
        self._fitted = False
        self._numeric_columns: List[str] = []
    
    def fit(self, data: pd.DataFrame) -> "Normalizer":
        """Fit the normalizer to the data.
        
        Args:
            data: Input DataFrame
        
        Returns:
            Self for method chaining
        """
        # Determine columns to normalize
        if self.columns:
            self._numeric_columns = [
                c for c in self.columns 
                if c in data.columns and np.issubdtype(data[c].dtype, np.number)
            ]
        else:
            self._numeric_columns = list(
                data.select_dtypes(include=[np.number]).columns
            )
        
        logger.info(
            f"Fitting {self.method.value} normalizer on "
            f"{len(self._numeric_columns)} columns"
        )
        
        # Fit scalers based on method
        for col in self._numeric_columns:
            values = data[col].dropna().values.reshape(-1, 1)
            
            if self.method == NormalizationMethod.ZSCORE:
                scaler = StandardScaler()
                scaler.fit(values)
            elif self.method == NormalizationMethod.MINMAX:
                scaler = MinMaxScaler()
                scaler.fit(values)
            elif self.method == NormalizationMethod.DECIMAL:
                # Store max absolute value for decimal scaling
                max_abs = np.abs(values).max()
                scaler = {"max_abs": max_abs, "scale": 10 ** np.ceil(np.log10(max_abs + 1))}
            elif self.method == NormalizationMethod.ROBUST:
                median = np.median(values)
                q75, q25 = np.percentile(values, [75, 25])
                iqr = q75 - q25
                scaler = {"median": median, "iqr": iqr if iqr != 0 else 1}
            
            self._scalers[col] = scaler
        
        self._fitted = True
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform the data using fitted normalizer.
        
        Args:
            data: Input DataFrame
        
        Returns:
            Normalized DataFrame
        
        Raises:
            ValueError: If normalizer has not been fitted
        """
        if not self._fitted:
            raise ValueError("Normalizer not fitted. Call fit() first.")
        
        result = data.copy()
        
        for col in self._numeric_columns:
            if col not in data.columns:
                continue
            
            values = data[col].values.reshape(-1, 1)
            scaler = self._scalers[col]
            
            if self.method in {NormalizationMethod.ZSCORE, NormalizationMethod.MINMAX}:
                # Handle NaN values
                mask = ~np.isnan(values.flatten())
                transformed = np.full(values.shape, np.nan)
                transformed[mask] = scaler.transform(values[mask].reshape(-1, 1)).flatten()
                result[col] = transformed.flatten()
            elif self.method == NormalizationMethod.DECIMAL:
                result[col] = values.flatten() / scaler["scale"]
            elif self.method == NormalizationMethod.ROBUST:
                result[col] = (values.flatten() - scaler["median"]) / scaler["iqr"]
        
        return result
    
    def get_stats(self) -> Dict[str, Dict[str, float]]:
        """Get normalization statistics.
        
        Returns:
            Dictionary with stats per column
        """
        if not self._fitted:
            return {}
        
        stats = {}
        for col, scaler in self._scalers.items():
            if self.method == NormalizationMethod.ZSCORE:
                stats[col] = {
                    "mean": float(scaler.mean_[0]),
                    "std": float(scaler.scale_[0]),
                }
            elif self.method == NormalizationMethod.MINMAX:
                stats[col] = {
                    "min": float(scaler.data_min_[0]),
                    "max": float(scaler.data_max_[0]),
                }
            elif self.method == NormalizationMethod.DECIMAL:
                stats[col] = {"scale": float(scaler["scale"])}
            elif self.method == NormalizationMethod.ROBUST:
                stats[col] = {
                    "median": float(scaler["median"]),
                    "iqr": float(scaler["iqr"]),
                }
        
        return stats


class Encoder(BaseTransformer):
    """Encode categorical variables using various methods.
    
    Supports Label encoding, One-hot encoding, and Frequency encoding.
    
    Example:
        >>> encoder = Encoder(method=EncodingMethod.LABEL)
        >>> df_encoded = encoder.fit_transform(df)
        
        >>> # Get mapping for a column
        >>> encoder.get_mapping('Category')
        {'Food': 0, 'Transport': 1, 'Entertainment': 2}
    """
    
    def __init__(
        self,
        method: EncodingMethod = EncodingMethod.LABEL,
        columns: Optional[List[str]] = None,
        handle_unknown: str = "ignore",
    ) -> None:
        """Initialize the Encoder.
        
        Args:
            method: Encoding method to use
            columns: Specific columns to encode (None for all categorical)
            handle_unknown: How to handle unknown categories ('ignore' or 'error')
        """
        self.method = method
        self.columns = columns
        self.handle_unknown = handle_unknown
        self._encoders: Dict[str, Any] = {}
        self._fitted = False
        self._categorical_columns: List[str] = []
    
    def fit(self, data: pd.DataFrame) -> "Encoder":
        """Fit the encoder to the data.
        
        Args:
            data: Input DataFrame
        
        Returns:
            Self for method chaining
        """
        # Determine columns to encode
        if self.columns:
            self._categorical_columns = [
                c for c in self.columns 
                if c in data.columns and data[c].dtype == "object"
            ]
        else:
            self._categorical_columns = list(
                data.select_dtypes(include=["object", "category"]).columns
            )
        
        logger.info(
            f"Fitting {self.method.value} encoder on "
            f"{len(self._categorical_columns)} columns"
        )
        
        for col in self._categorical_columns:
            values = data[col].dropna().unique()
            
            if self.method == EncodingMethod.LABEL:
                encoder = SklearnLabelEncoder()
                encoder.fit(values)
            elif self.method == EncodingMethod.ONEHOT:
                encoder = SklearnOneHotEncoder(
                    sparse_output=False,
                    handle_unknown=self.handle_unknown
                )
                encoder.fit(values.reshape(-1, 1))
            elif self.method == EncodingMethod.FREQUENCY:
                freq = data[col].value_counts(normalize=True).to_dict()
                encoder = freq
            
            self._encoders[col] = encoder
        
        self._fitted = True
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform the data using fitted encoder.
        
        Args:
            data: Input DataFrame
        
        Returns:
            Encoded DataFrame
        """
        if not self._fitted:
            raise ValueError("Encoder not fitted. Call fit() first.")
        
        result = data.copy()
        
        for col in self._categorical_columns:
            if col not in data.columns:
                continue
            
            encoder = self._encoders[col]
            
            if self.method == EncodingMethod.LABEL:
                # Handle unknown categories
                mask = data[col].isin(encoder.classes_)
                result[col] = -1  # Default for unknown
                result.loc[mask, col] = encoder.transform(data.loc[mask, col])
            elif self.method == EncodingMethod.ONEHOT:
                encoded = encoder.transform(data[col].values.reshape(-1, 1))
                feature_names = [f"{col}_{cat}" for cat in encoder.categories_[0]]
                for i, name in enumerate(feature_names):
                    result[name] = encoded[:, i]
                result = result.drop(columns=[col])
            elif self.method == EncodingMethod.FREQUENCY:
                result[col] = data[col].map(encoder).fillna(0)
        
        return result
    
    def get_mapping(self, column: str) -> Dict[str, int]:
        """Get the encoding mapping for a column.
        
        Args:
            column: Column name
        
        Returns:
            Dictionary mapping categories to encoded values
        """
        if column not in self._encoders:
            raise ValueError(f"Column '{column}' not encoded")
        
        encoder = self._encoders[column]
        
        if self.method == EncodingMethod.LABEL:
            return {cat: i for i, cat in enumerate(encoder.classes_)}
        elif self.method == EncodingMethod.FREQUENCY:
            return encoder
        
        return {}


class Preprocessor:
    """Complete preprocessing pipeline combining normalization and encoding.
    
    This class provides a unified interface for preprocessing data,
    handling both numerical normalization and categorical encoding.
    
    Example:
        >>> preprocessor = Preprocessor(
        ...     normalization_method=NormalizationMethod.ZSCORE,
        ...     encoding_method=EncodingMethod.LABEL
        ... )
        >>> df_processed = preprocessor.fit_transform(df)
    """
    
    def __init__(
        self,
        normalization_method: NormalizationMethod = NormalizationMethod.ZSCORE,
        encoding_method: EncodingMethod = EncodingMethod.LABEL,
        handle_missing: str = "drop",
        numeric_columns: Optional[List[str]] = None,
        categorical_columns: Optional[List[str]] = None,
    ) -> None:
        """Initialize the Preprocessor.
        
        Args:
            normalization_method: Method for normalizing numeric columns
            encoding_method: Method for encoding categorical columns
            handle_missing: How to handle missing values ('drop', 'mean', 'median', 'mode')
            numeric_columns: Specific numeric columns to process
            categorical_columns: Specific categorical columns to process
        """
        self.handle_missing = handle_missing
        
        self.normalizer = Normalizer(
            method=normalization_method,
            columns=numeric_columns
        )
        self.encoder = Encoder(
            method=encoding_method,
            columns=categorical_columns
        )
        self._fitted = False
    
    def fit(self, data: pd.DataFrame) -> "Preprocessor":
        """Fit the preprocessor to the data.
        
        Args:
            data: Input DataFrame
        
        Returns:
            Self for method chaining
        """
        # Handle missing values first
        processed = self._handle_missing(data)
        
        # Fit transformers
        self.normalizer.fit(processed)
        self.encoder.fit(processed)
        
        self._fitted = True
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform the data using fitted preprocessor.
        
        Args:
            data: Input DataFrame
        
        Returns:
            Preprocessed DataFrame
        """
        if not self._fitted:
            raise ValueError("Preprocessor not fitted. Call fit() first.")
        
        processed = self._handle_missing(data)
        processed = self.normalizer.transform(processed)
        processed = self.encoder.transform(processed)
        
        return processed
    
    def fit_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in one step.
        
        Args:
            data: Input DataFrame
        
        Returns:
            Preprocessed DataFrame
        """
        return self.fit(data).transform(data)
    
    def _handle_missing(self, data: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in the data.
        
        Args:
            data: Input DataFrame
        
        Returns:
            DataFrame with missing values handled
        """
        if self.handle_missing == "drop":
            return data.dropna()
        
        result = data.copy()
        
        for col in result.columns:
            if result[col].isnull().any():
                if np.issubdtype(result[col].dtype, np.number):
                    if self.handle_missing == "mean":
                        result[col].fillna(result[col].mean(), inplace=True)
                    elif self.handle_missing == "median":
                        result[col].fillna(result[col].median(), inplace=True)
                else:
                    if self.handle_missing == "mode":
                        result[col].fillna(result[col].mode().iloc[0], inplace=True)
        
        return result
    
    def get_summary(self) -> Dict[str, Any]:
        """Get preprocessing summary.
        
        Returns:
            Dictionary with preprocessing details
        """
        return {
            "normalization_stats": self.normalizer.get_stats(),
            "encoded_columns": list(self.encoder._encoders.keys()),
            "fitted": self._fitted,
        }
