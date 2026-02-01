"""
Configuration settings for Finance Intelligence platform.

This module provides centralized configuration management with
type-safe settings using dataclasses and environment variable support.
"""

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional
import logging
import os


class LogLevel(str, Enum):
    """Logging level enumeration."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class PlotStyle(str, Enum):
    """Matplotlib/Seaborn plot style options."""
    DARKGRID = "darkgrid"
    WHITEGRID = "whitegrid"
    DARK = "dark"
    WHITE = "white"
    TICKS = "ticks"


@dataclass
class VisualizationConfig:
    """Configuration for visualization settings.
    
    Attributes:
        style: Seaborn plot style
        figure_size: Default figure size (width, height)
        dpi: Figure resolution in dots per inch
        color_palette: Name of the color palette to use
        font_scale: Scaling factor for fonts
        save_format: Default format for saving figures
    """
    style: PlotStyle = PlotStyle.WHITEGRID
    figure_size: tuple = (12, 8)
    dpi: int = 150
    color_palette: str = "husl"
    font_scale: float = 1.2
    save_format: str = "png"
    
    def apply(self) -> None:
        """Apply visualization settings to matplotlib/seaborn."""
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        sns.set_style(self.style.value)
        sns.set_palette(self.color_palette)
        sns.set_context("notebook", font_scale=self.font_scale)
        plt.rcParams["figure.figsize"] = self.figure_size
        plt.rcParams["figure.dpi"] = self.dpi


@dataclass
class MiningConfig:
    """Configuration for association rule mining.
    
    Attributes:
        min_support: Minimum support threshold
        min_confidence: Minimum confidence threshold
        min_lift: Minimum lift threshold
        max_itemset_size: Maximum size of itemsets to mine
        use_colnames: Whether to use column names in itemsets
    """
    min_support: float = 0.01
    min_confidence: float = 0.5
    min_lift: float = 1.0
    max_itemset_size: Optional[int] = None
    use_colnames: bool = True


@dataclass
class ClusteringConfig:
    """Configuration for clustering algorithms.
    
    Attributes:
        n_clusters: Default number of clusters
        random_state: Random seed for reproducibility
        max_iter: Maximum iterations for iterative algorithms
        n_init: Number of initializations
        scale_features: Whether to scale features before clustering
    """
    n_clusters: int = 5
    random_state: int = 42
    max_iter: int = 300
    n_init: int = 10
    scale_features: bool = True


@dataclass
class Settings:
    """Main configuration settings for the Finance Intelligence platform.
    
    This class provides centralized configuration management with sensible
    defaults that can be overridden via environment variables or direct
    instantiation.
    
    Example:
        >>> settings = Settings()
        >>> settings.visualization.apply()
        >>> print(settings.mining.min_support)
        0.01
        
        >>> # Override with custom values
        >>> settings = Settings(
        ...     log_level=LogLevel.DEBUG,
        ...     mining=MiningConfig(min_support=0.05)
        ... )
    """
    # General settings
    project_name: str = "Finance Intelligence"
    log_level: LogLevel = LogLevel.INFO
    data_dir: Path = field(default_factory=lambda: Path("data"))
    output_dir: Path = field(default_factory=lambda: Path("output"))
    
    # Module-specific configurations
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    mining: MiningConfig = field(default_factory=MiningConfig)
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)
    
    def __post_init__(self) -> None:
        """Initialize settings and configure logging."""
        # Convert string paths to Path objects
        if isinstance(self.data_dir, str):
            self.data_dir = Path(self.data_dir)
        if isinstance(self.output_dir, str):
            self.output_dir = Path(self.output_dir)
            
        # Create directories if they don't exist
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Configure logging
        self._setup_logging()
    
    def _setup_logging(self) -> None:
        """Configure logging based on settings."""
        logging.basicConfig(
            level=getattr(logging, self.log_level.value),
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
    
    @classmethod
    def from_env(cls) -> "Settings":
        """Create settings from environment variables.
        
        Environment variables:
            - FI_LOG_LEVEL: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
            - FI_DATA_DIR: Path to data directory
            - FI_OUTPUT_DIR: Path to output directory
            - FI_MIN_SUPPORT: Minimum support for association mining
            - FI_N_CLUSTERS: Default number of clusters
        
        Returns:
            Settings instance configured from environment
        """
        log_level = LogLevel(os.getenv("FI_LOG_LEVEL", "INFO"))
        data_dir = Path(os.getenv("FI_DATA_DIR", "data"))
        output_dir = Path(os.getenv("FI_OUTPUT_DIR", "output"))
        
        mining_config = MiningConfig(
            min_support=float(os.getenv("FI_MIN_SUPPORT", "0.01"))
        )
        
        clustering_config = ClusteringConfig(
            n_clusters=int(os.getenv("FI_N_CLUSTERS", "5"))
        )
        
        return cls(
            log_level=log_level,
            data_dir=data_dir,
            output_dir=output_dir,
            mining=mining_config,
            clustering=clustering_config
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert settings to dictionary representation.
        
        Returns:
            Dictionary containing all settings
        """
        return {
            "project_name": self.project_name,
            "log_level": self.log_level.value,
            "data_dir": str(self.data_dir),
            "output_dir": str(self.output_dir),
            "visualization": {
                "style": self.visualization.style.value,
                "figure_size": self.visualization.figure_size,
                "dpi": self.visualization.dpi,
                "color_palette": self.visualization.color_palette,
            },
            "mining": {
                "min_support": self.mining.min_support,
                "min_confidence": self.mining.min_confidence,
                "min_lift": self.mining.min_lift,
            },
            "clustering": {
                "n_clusters": self.clustering.n_clusters,
                "random_state": self.clustering.random_state,
            }
        }


# Global default settings instance
default_settings = Settings()
