"""
Data loading utilities for Finance Intelligence.

This module provides robust data loading capabilities with automatic
type detection, validation, and error handling.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import logging

import pandas as pd
import numpy as np


logger = logging.getLogger(__name__)


class DataLoaderError(Exception):
    """Exception raised for data loading errors."""
    pass


class DataLoader:
    """Robust data loader with automatic type detection and validation.
    
    This class provides a unified interface for loading data from various
    file formats including CSV, Excel, and JSON. It includes automatic
    type inference, missing value handling, and basic validation.
    
    Attributes:
        data: The loaded DataFrame
        file_path: Path to the loaded file
        metadata: Dictionary containing data metadata
    
    Example:
        >>> loader = DataLoader()
        >>> df = loader.load("transactions.csv")
        >>> print(loader.metadata)
        {'rows': 1000, 'columns': 10, 'missing_values': 50}
        
        >>> # Load with specific options
        >>> df = loader.load("data.xlsx", sheet_name="Sheet1")
    """
    
    SUPPORTED_FORMATS = {".csv", ".xlsx", ".xls", ".json", ".parquet"}
    
    def __init__(self) -> None:
        """Initialize the DataLoader."""
        self.data: Optional[pd.DataFrame] = None
        self.file_path: Optional[Path] = None
        self.metadata: Dict[str, Any] = {}
    
    def load(
        self,
        file_path: Union[str, Path],
        **kwargs: Any
    ) -> pd.DataFrame:
        """Load data from a file.
        
        Args:
            file_path: Path to the data file
            **kwargs: Additional arguments passed to the pandas reader
        
        Returns:
            Loaded DataFrame
        
        Raises:
            DataLoaderError: If the file cannot be loaded
            FileNotFoundError: If the file does not exist
            ValueError: If the file format is not supported
        """
        self.file_path = Path(file_path)
        
        if not self.file_path.exists():
            raise FileNotFoundError(f"File not found: {self.file_path}")
        
        suffix = self.file_path.suffix.lower()
        if suffix not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported file format: {suffix}. "
                f"Supported formats: {self.SUPPORTED_FORMATS}"
            )
        
        logger.info(f"Loading data from {self.file_path}")
        
        try:
            if suffix == ".csv":
                self.data = self._load_csv(**kwargs)
            elif suffix in {".xlsx", ".xls"}:
                self.data = self._load_excel(**kwargs)
            elif suffix == ".json":
                self.data = self._load_json(**kwargs)
            elif suffix == ".parquet":
                self.data = self._load_parquet(**kwargs)
            
            self._compute_metadata()
            logger.info(
                f"Loaded {self.metadata['rows']} rows and "
                f"{self.metadata['columns']} columns"
            )
            
            return self.data
            
        except Exception as e:
            raise DataLoaderError(f"Failed to load {self.file_path}: {e}") from e
    
    def _load_csv(self, **kwargs: Any) -> pd.DataFrame:
        """Load CSV file with sensible defaults."""
        defaults = {
            "encoding": "utf-8",
            "parse_dates": True,
            "infer_datetime_format": True,
        }
        defaults.update(kwargs)
        return pd.read_csv(self.file_path, **defaults)
    
    def _load_excel(self, **kwargs: Any) -> pd.DataFrame:
        """Load Excel file."""
        defaults = {"sheet_name": 0}
        defaults.update(kwargs)
        return pd.read_excel(self.file_path, **defaults)
    
    def _load_json(self, **kwargs: Any) -> pd.DataFrame:
        """Load JSON file."""
        return pd.read_json(self.file_path, **kwargs)
    
    def _load_parquet(self, **kwargs: Any) -> pd.DataFrame:
        """Load Parquet file."""
        return pd.read_parquet(self.file_path, **kwargs)
    
    def _compute_metadata(self) -> None:
        """Compute and store metadata about the loaded data."""
        if self.data is None:
            return
        
        self.metadata = {
            "file_path": str(self.file_path),
            "rows": len(self.data),
            "columns": len(self.data.columns),
            "column_names": list(self.data.columns),
            "dtypes": {col: str(dtype) for col, dtype in self.data.dtypes.items()},
            "missing_values": int(self.data.isnull().sum().sum()),
            "missing_by_column": self.data.isnull().sum().to_dict(),
            "memory_usage_mb": round(
                self.data.memory_usage(deep=True).sum() / 1024 / 1024, 2
            ),
            "numeric_columns": list(
                self.data.select_dtypes(include=[np.number]).columns
            ),
            "categorical_columns": list(
                self.data.select_dtypes(include=["object", "category"]).columns
            ),
        }
    
    def get_summary(self) -> pd.DataFrame:
        """Get a summary of the loaded data.
        
        Returns:
            DataFrame with column statistics
        """
        if self.data is None:
            raise DataLoaderError("No data loaded. Call load() first.")
        
        return self.data.describe(include="all")
    
    def validate(
        self,
        required_columns: Optional[List[str]] = None,
        max_missing_ratio: float = 0.5,
    ) -> Dict[str, Any]:
        """Validate the loaded data.
        
        Args:
            required_columns: List of columns that must be present
            max_missing_ratio: Maximum ratio of missing values allowed per column
        
        Returns:
            Dictionary with validation results
        
        Raises:
            DataLoaderError: If no data is loaded
        """
        if self.data is None:
            raise DataLoaderError("No data loaded. Call load() first.")
        
        issues = []
        warnings = []
        
        # Check required columns
        if required_columns:
            missing_cols = set(required_columns) - set(self.data.columns)
            if missing_cols:
                issues.append(f"Missing required columns: {missing_cols}")
        
        # Check missing value ratio
        for col in self.data.columns:
            missing_ratio = self.data[col].isnull().mean()
            if missing_ratio > max_missing_ratio:
                warnings.append(
                    f"Column '{col}' has {missing_ratio:.1%} missing values"
                )
        
        # Check for duplicate rows
        duplicate_count = self.data.duplicated().sum()
        if duplicate_count > 0:
            warnings.append(f"Found {duplicate_count} duplicate rows")
        
        return {
            "is_valid": len(issues) == 0,
            "issues": issues,
            "warnings": warnings,
        }
    
    def sample(self, n: int = 5, random: bool = False) -> pd.DataFrame:
        """Get a sample of the data.
        
        Args:
            n: Number of rows to return
            random: If True, return random sample; otherwise return first n rows
        
        Returns:
            Sample DataFrame
        """
        if self.data is None:
            raise DataLoaderError("No data loaded. Call load() first.")
        
        if random:
            return self.data.sample(n=min(n, len(self.data)))
        return self.data.head(n)
