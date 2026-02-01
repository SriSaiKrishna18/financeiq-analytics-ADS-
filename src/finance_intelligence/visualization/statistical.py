"""
Statistical visualization plots for Finance Intelligence.

This module provides statistical visualizations including histograms,
box plots, violin plots, density plots, and more.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from finance_intelligence.visualization.charts import FINANCE_PALETTE, CHART_STYLE


class StatisticalPlots:
    """Statistical visualization generator.
    
    Provides methods for creating statistical plots to analyze
    data distributions and relationships.
    
    Example:
        >>> stats = StatisticalPlots()
        >>> fig = stats.histogram(df, 'Amount', bins=30)
        >>> fig = stats.boxplot(df, x='Category', y='Amount')
    """
    
    def __init__(
        self,
        palette: Optional[List[str]] = None,
        figsize: Tuple[int, int] = (12, 8),
    ) -> None:
        """Initialize StatisticalPlots.
        
        Args:
            palette: Custom color palette
            figsize: Default figure size
        """
        self.palette = palette or FINANCE_PALETTE
        self.figsize = figsize
        self._apply_style()
    
    def _apply_style(self) -> None:
        """Apply chart styling."""
        sns.set_style("whitegrid")
        sns.set_palette(self.palette)
        plt.rcParams.update(CHART_STYLE)
    
    def histogram(
        self,
        data: pd.DataFrame,
        column: str,
        bins: int = 30,
        kde: bool = True,
        title: Optional[str] = None,
        xlabel: Optional[str] = None,
        ylabel: str = "Frequency",
        color: Optional[str] = None,
        ax: Optional[plt.Axes] = None,
    ) -> plt.Figure:
        """Create a histogram with optional KDE overlay.
        
        Args:
            data: Input DataFrame
            column: Column to plot
            bins: Number of bins
            kde: Show kernel density estimate
            title: Chart title
            xlabel: X-axis label
            ylabel: Y-axis label
            color: Bar color
            ax: Matplotlib axes
        
        Returns:
            Matplotlib Figure object
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.get_figure()
        
        sns.histplot(
            data=data,
            x=column,
            bins=bins,
            kde=kde,
            color=color or self.palette[0],
            ax=ax,
            edgecolor="white",
            linewidth=0.5,
        )
        
        ax.set_title(title or f"Distribution of {column}", fontweight="bold", fontsize=14)
        ax.set_xlabel(xlabel or column)
        ax.set_ylabel(ylabel)
        
        # Add statistics annotation
        mean_val = data[column].mean()
        median_val = data[column].median()
        ax.axvline(mean_val, color="red", linestyle="--", label=f"Mean: {mean_val:.2f}")
        ax.axvline(median_val, color="green", linestyle="-.", label=f"Median: {median_val:.2f}")
        ax.legend()
        
        plt.tight_layout()
        return fig
    
    def boxplot(
        self,
        data: pd.DataFrame,
        x: Optional[str] = None,
        y: str = None,
        title: Optional[str] = None,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        orient: str = "v",
        showfliers: bool = True,
        ax: Optional[plt.Axes] = None,
    ) -> plt.Figure:
        """Create a box plot.
        
        Args:
            data: Input DataFrame
            x: Column for categories (optional)
            y: Column for values
            title: Chart title
            xlabel: X-axis label
            ylabel: Y-axis label
            orient: Orientation ('v' or 'h')
            showfliers: Show outlier points
            ax: Matplotlib axes
        
        Returns:
            Matplotlib Figure object
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.get_figure()
        
        sns.boxplot(
            data=data,
            x=x,
            y=y,
            orient=orient,
            palette=self.palette,
            showfliers=showfliers,
            ax=ax,
        )
        
        title_text = title or f"Box Plot of {y}" + (f" by {x}" if x else "")
        ax.set_title(title_text, fontweight="bold", fontsize=14)
        ax.set_xlabel(xlabel or (x or ""))
        ax.set_ylabel(ylabel or (y or ""))
        
        if x and orient == "v":
            plt.xticks(rotation=45, ha="right")
        
        plt.tight_layout()
        return fig
    
    def violin(
        self,
        data: pd.DataFrame,
        x: Optional[str] = None,
        y: str = None,
        title: Optional[str] = None,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        split: bool = False,
        inner: str = "box",
        ax: Optional[plt.Axes] = None,
    ) -> plt.Figure:
        """Create a violin plot.
        
        Args:
            data: Input DataFrame
            x: Column for categories (optional)
            y: Column for values
            title: Chart title
            xlabel: X-axis label
            ylabel: Y-axis label
            split: Split violins for comparison
            inner: Inner representation ('box', 'quartile', 'point', 'stick')
            ax: Matplotlib axes
        
        Returns:
            Matplotlib Figure object
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.get_figure()
        
        sns.violinplot(
            data=data,
            x=x,
            y=y,
            split=split,
            inner=inner,
            palette=self.palette,
            ax=ax,
        )
        
        title_text = title or f"Violin Plot of {y}" + (f" by {x}" if x else "")
        ax.set_title(title_text, fontweight="bold", fontsize=14)
        ax.set_xlabel(xlabel or (x or ""))
        ax.set_ylabel(ylabel or (y or ""))
        
        if x:
            plt.xticks(rotation=45, ha="right")
        
        plt.tight_layout()
        return fig
    
    def density(
        self,
        data: pd.DataFrame,
        column: str,
        hue: Optional[str] = None,
        title: Optional[str] = None,
        xlabel: Optional[str] = None,
        ylabel: str = "Density",
        fill: bool = True,
        ax: Optional[plt.Axes] = None,
    ) -> plt.Figure:
        """Create a density (KDE) plot.
        
        Args:
            data: Input DataFrame
            column: Column to plot
            hue: Column for grouping
            title: Chart title
            xlabel: X-axis label
            ylabel: Y-axis label
            fill: Fill under the curve
            ax: Matplotlib axes
        
        Returns:
            Matplotlib Figure object
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.get_figure()
        
        sns.kdeplot(
            data=data,
            x=column,
            hue=hue,
            fill=fill,
            palette=self.palette,
            ax=ax,
            alpha=0.5,
        )
        
        ax.set_title(title or f"Density Plot of {column}", fontweight="bold", fontsize=14)
        ax.set_xlabel(xlabel or column)
        ax.set_ylabel(ylabel)
        
        if hue:
            ax.legend(title=hue)
        
        plt.tight_layout()
        return fig
    
    def rug(
        self,
        data: pd.DataFrame,
        column: str,
        hue: Optional[str] = None,
        title: Optional[str] = None,
        height: float = 0.1,
        ax: Optional[plt.Axes] = None,
    ) -> plt.Figure:
        """Create a rug plot.
        
        Args:
            data: Input DataFrame
            column: Column to plot
            hue: Column for grouping
            title: Chart title
            height: Height of rug ticks
            ax: Matplotlib axes
        
        Returns:
            Matplotlib Figure object
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.get_figure()
        
        sns.rugplot(
            data=data,
            x=column,
            hue=hue,
            height=height,
            palette=self.palette,
            ax=ax,
        )
        
        ax.set_title(title or f"Rug Plot of {column}", fontweight="bold", fontsize=14)
        ax.set_xlabel(column)
        
        plt.tight_layout()
        return fig
    
    def swarm(
        self,
        data: pd.DataFrame,
        x: str,
        y: str,
        hue: Optional[str] = None,
        title: Optional[str] = None,
        size: float = 5,
        ax: Optional[plt.Axes] = None,
    ) -> plt.Figure:
        """Create a swarm plot.
        
        Args:
            data: Input DataFrame
            x: Column for categories
            y: Column for values
            hue: Column for coloring
            title: Chart title
            size: Point size
            ax: Matplotlib axes
        
        Returns:
            Matplotlib Figure object
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.get_figure()
        
        sns.swarmplot(
            data=data,
            x=x,
            y=y,
            hue=hue,
            size=size,
            palette=self.palette,
            ax=ax,
        )
        
        ax.set_title(title or f"Swarm Plot of {y} by {x}", fontweight="bold", fontsize=14)
        plt.xticks(rotation=45, ha="right")
        
        plt.tight_layout()
        return fig
    
    def strip(
        self,
        data: pd.DataFrame,
        x: str,
        y: str,
        hue: Optional[str] = None,
        title: Optional[str] = None,
        jitter: bool = True,
        ax: Optional[plt.Axes] = None,
    ) -> plt.Figure:
        """Create a strip (dot) plot.
        
        Args:
            data: Input DataFrame
            x: Column for categories
            y: Column for values
            hue: Column for coloring
            title: Chart title
            jitter: Add jitter to points
            ax: Matplotlib axes
        
        Returns:
            Matplotlib Figure object
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.get_figure()
        
        sns.stripplot(
            data=data,
            x=x,
            y=y,
            hue=hue,
            jitter=jitter,
            palette=self.palette,
            alpha=0.7,
            ax=ax,
        )
        
        ax.set_title(title or f"Strip Plot of {y} by {x}", fontweight="bold", fontsize=14)
        plt.xticks(rotation=45, ha="right")
        
        plt.tight_layout()
        return fig


# Convenience functions
def plot_histogram(data: pd.DataFrame, column: str, **kwargs: Any) -> plt.Figure:
    """Create a histogram (convenience function)."""
    stats = StatisticalPlots()
    return stats.histogram(data, column, **kwargs)


def plot_boxplot(data: pd.DataFrame, y: str, x: Optional[str] = None, **kwargs: Any) -> plt.Figure:
    """Create a box plot (convenience function)."""
    stats = StatisticalPlots()
    return stats.boxplot(data, x=x, y=y, **kwargs)


def plot_violin(data: pd.DataFrame, y: str, x: Optional[str] = None, **kwargs: Any) -> plt.Figure:
    """Create a violin plot (convenience function)."""
    stats = StatisticalPlots()
    return stats.violin(data, x=x, y=y, **kwargs)


def plot_density(data: pd.DataFrame, column: str, **kwargs: Any) -> plt.Figure:
    """Create a density plot (convenience function)."""
    stats = StatisticalPlots()
    return stats.density(data, column, **kwargs)
