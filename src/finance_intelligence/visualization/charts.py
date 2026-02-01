"""
Basic chart types for Finance Intelligence.

This module provides production-ready visualizations for common
chart types including bar, pie, scatter, and line charts.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import logging

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import seaborn as sns


logger = logging.getLogger(__name__)

# Professional color palettes
FINANCE_PALETTE = [
    "#2E86AB",  # Blue
    "#A23B72",  # Magenta
    "#F18F01",  # Orange
    "#C73E1D",  # Red
    "#3B1F2B",  # Dark
    "#95C623",  # Green
    "#6B4C9A",  # Purple
    "#00A9A5",  # Teal
    "#E8D21D",  # Yellow
    "#7B8CDE",  # Light Blue
]

# Chart style configuration
CHART_STYLE = {
    "figure.figsize": (12, 8),
    "figure.dpi": 150,
    "axes.titlesize": 16,
    "axes.labelsize": 12,
    "axes.titleweight": "bold",
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "font.family": "sans-serif",
}


def apply_finance_style() -> None:
    """Apply the Finance Intelligence chart style."""
    plt.rcParams.update(CHART_STYLE)
    sns.set_palette(FINANCE_PALETTE)
    sns.set_style("whitegrid")


class FinanceCharts:
    """Professional chart generation for financial data.
    
    This class provides a unified interface for creating publication-ready
    visualizations with consistent styling and export capabilities.
    
    Example:
        >>> charts = FinanceCharts()
        >>> fig = charts.bar(df, x='Category', y='Amount', title='Spending by Category')
        >>> charts.save(fig, 'spending_chart.png')
    """
    
    def __init__(
        self,
        style: str = "whitegrid",
        palette: Optional[List[str]] = None,
        figsize: Tuple[int, int] = (12, 8),
    ) -> None:
        """Initialize FinanceCharts.
        
        Args:
            style: Seaborn style name
            palette: Custom color palette
            figsize: Default figure size
        """
        self.style = style
        self.palette = palette or FINANCE_PALETTE
        self.figsize = figsize
        self._apply_style()
    
    def _apply_style(self) -> None:
        """Apply chart styling."""
        sns.set_style(self.style)
        sns.set_palette(self.palette)
        plt.rcParams.update(CHART_STYLE)
        plt.rcParams["figure.figsize"] = self.figsize
    
    def bar(
        self,
        data: pd.DataFrame,
        x: str,
        y: str,
        title: Optional[str] = None,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        top_n: Optional[int] = None,
        horizontal: bool = False,
        color: Optional[str] = None,
        ax: Optional[plt.Axes] = None,
    ) -> plt.Figure:
        """Create a bar chart.
        
        Args:
            data: Input DataFrame
            x: Column for x-axis (categories)
            y: Column for y-axis (values)
            title: Chart title
            xlabel: X-axis label
            ylabel: Y-axis label
            top_n: Show only top N categories
            horizontal: Create horizontal bar chart
            color: Bar color
            ax: Matplotlib axes to plot on
        
        Returns:
            Matplotlib Figure object
        """
        plot_data = data.copy()
        
        # Filter to top N if specified
        if top_n:
            top_categories = plot_data.groupby(x)[y].sum().nlargest(top_n).index
            plot_data = plot_data[plot_data[x].isin(top_categories)]
        
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.get_figure()
        
        if horizontal:
            sns.barplot(data=plot_data, y=x, x=y, ax=ax, color=color or self.palette[0])
        else:
            sns.barplot(data=plot_data, x=x, y=y, ax=ax, color=color or self.palette[0])
        
        ax.set_title(title or f"{y} by {x}", fontweight="bold", fontsize=14)
        ax.set_xlabel(xlabel or x)
        ax.set_ylabel(ylabel or y)
        
        # Rotate x-axis labels for better readability
        if not horizontal:
            plt.xticks(rotation=45, ha="right")
        
        plt.tight_layout()
        return fig
    
    def pie(
        self,
        data: pd.DataFrame,
        values: str,
        names: str,
        title: Optional[str] = None,
        top_n: int = 10,
        show_percentage: bool = True,
        explode_largest: bool = False,
        ax: Optional[plt.Axes] = None,
    ) -> plt.Figure:
        """Create a pie chart.
        
        Args:
            data: Input DataFrame
            values: Column for values
            names: Column for category names
            title: Chart title
            top_n: Number of top categories to show
            show_percentage: Show percentage labels
            explode_largest: Explode the largest slice
            ax: Matplotlib axes to plot on
        
        Returns:
            Matplotlib Figure object
        """
        # Aggregate data
        agg_data = data.groupby(names)[values].sum().nlargest(top_n)
        
        # Add "Other" category for remaining
        total = data[values].sum()
        other = total - agg_data.sum()
        if other > 0:
            agg_data["Other"] = other
        
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 10))
        else:
            fig = ax.get_figure()
        
        # Create explode array
        explode = None
        if explode_largest:
            explode = [0.05 if i == 0 else 0 for i in range(len(agg_data))]
        
        wedges, texts, autotexts = ax.pie(
            agg_data.values,
            labels=agg_data.index,
            autopct="%1.1f%%" if show_percentage else None,
            colors=self.palette[:len(agg_data)],
            explode=explode,
            shadow=True,
            startangle=90,
        )
        
        ax.set_title(title or f"Distribution of {values}", fontweight="bold", fontsize=14)
        
        return fig
    
    def scatter(
        self,
        data: pd.DataFrame,
        x: str,
        y: str,
        hue: Optional[str] = None,
        size: Optional[str] = None,
        title: Optional[str] = None,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        alpha: float = 0.7,
        ax: Optional[plt.Axes] = None,
    ) -> plt.Figure:
        """Create a scatter plot.
        
        Args:
            data: Input DataFrame
            x: Column for x-axis
            y: Column for y-axis
            hue: Column for color grouping
            size: Column for point size
            title: Chart title
            xlabel: X-axis label
            ylabel: Y-axis label
            alpha: Point transparency
            ax: Matplotlib axes to plot on
        
        Returns:
            Matplotlib Figure object
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.get_figure()
        
        sns.scatterplot(
            data=data,
            x=x,
            y=y,
            hue=hue,
            size=size,
            alpha=alpha,
            palette=self.palette,
            ax=ax,
        )
        
        ax.set_title(title or f"{y} vs {x}", fontweight="bold", fontsize=14)
        ax.set_xlabel(xlabel or x)
        ax.set_ylabel(ylabel or y)
        
        if hue:
            ax.legend(title=hue, bbox_to_anchor=(1.05, 1), loc="upper left")
        
        plt.tight_layout()
        return fig
    
    def line(
        self,
        data: pd.DataFrame,
        x: str,
        y: str,
        hue: Optional[str] = None,
        title: Optional[str] = None,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        markers: bool = True,
        ax: Optional[plt.Axes] = None,
    ) -> plt.Figure:
        """Create a line chart.
        
        Args:
            data: Input DataFrame
            x: Column for x-axis
            y: Column for y-axis
            hue: Column for grouping lines
            title: Chart title
            xlabel: X-axis label
            ylabel: Y-axis label
            markers: Show data point markers
            ax: Matplotlib axes to plot on
        
        Returns:
            Matplotlib Figure object
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.get_figure()
        
        sns.lineplot(
            data=data,
            x=x,
            y=y,
            hue=hue,
            marker="o" if markers else None,
            palette=self.palette,
            ax=ax,
        )
        
        ax.set_title(title or f"{y} over {x}", fontweight="bold", fontsize=14)
        ax.set_xlabel(xlabel or x)
        ax.set_ylabel(ylabel or y)
        
        if hue:
            ax.legend(title=hue, bbox_to_anchor=(1.05, 1), loc="upper left")
        
        plt.tight_layout()
        return fig
    
    def save(
        self,
        fig: plt.Figure,
        filename: Union[str, Path],
        dpi: int = 150,
        transparent: bool = False,
    ) -> Path:
        """Save figure to file.
        
        Args:
            fig: Matplotlib figure to save
            filename: Output filename
            dpi: Resolution in dots per inch
            transparent: Use transparent background
        
        Returns:
            Path to saved file
        """
        filepath = Path(filename)
        fig.savefig(
            filepath,
            dpi=dpi,
            bbox_inches="tight",
            transparent=transparent,
        )
        logger.info(f"Saved chart to {filepath}")
        return filepath


# Convenience functions
def plot_bar(
    data: pd.DataFrame,
    x: str,
    y: str,
    **kwargs: Any
) -> plt.Figure:
    """Create a bar chart (convenience function)."""
    charts = FinanceCharts()
    return charts.bar(data, x, y, **kwargs)


def plot_pie(
    data: pd.DataFrame,
    values: str,
    names: str,
    **kwargs: Any
) -> plt.Figure:
    """Create a pie chart (convenience function)."""
    charts = FinanceCharts()
    return charts.pie(data, values, names, **kwargs)


def plot_scatter(
    data: pd.DataFrame,
    x: str,
    y: str,
    **kwargs: Any
) -> plt.Figure:
    """Create a scatter plot (convenience function)."""
    charts = FinanceCharts()
    return charts.scatter(data, x, y, **kwargs)


def plot_line(
    data: pd.DataFrame,
    x: str,
    y: str,
    **kwargs: Any
) -> plt.Figure:
    """Create a line chart (convenience function)."""
    charts = FinanceCharts()
    return charts.line(data, x, y, **kwargs)
