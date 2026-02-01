"""
Advanced visualization plots for Finance Intelligence.

This module provides advanced visualizations including radar charts,
Pareto charts, heatmaps, and other sophisticated plot types.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from finance_intelligence.visualization.charts import FINANCE_PALETTE, CHART_STYLE


class AdvancedPlots:
    """Advanced visualization generator.
    
    Provides methods for creating sophisticated visualizations
    for in-depth data analysis.
    
    Example:
        >>> advanced = AdvancedPlots()
        >>> fig = advanced.radar(df, categories=['Food', 'Transport', 'Bills'], values=[100, 80, 60])
        >>> fig = advanced.heatmap(df.corr(), title='Correlation Matrix')
    """
    
    def __init__(
        self,
        palette: Optional[List[str]] = None,
        figsize: Tuple[int, int] = (12, 8),
    ) -> None:
        """Initialize AdvancedPlots.
        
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
    
    def radar(
        self,
        categories: List[str],
        values: List[float],
        title: Optional[str] = None,
        fill: bool = True,
        color: Optional[str] = None,
        ax: Optional[plt.Axes] = None,
    ) -> plt.Figure:
        """Create a radar (spider) chart.
        
        Args:
            categories: Category labels
            values: Values for each category
            title: Chart title
            fill: Fill the radar polygon
            color: Line/fill color
            ax: Matplotlib axes (must be polar)
        
        Returns:
            Matplotlib Figure object
        """
        # Number of categories
        n = len(categories)
        
        # Compute angle for each category
        angles = [i / float(n) * 2 * np.pi for i in range(n)]
        angles += angles[:1]  # Complete the loop
        
        # Complete the values loop
        values_loop = list(values) + [values[0]]
        
        # Create polar subplot
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, polar=True)
        
        # Draw the chart
        color = color or self.palette[0]
        ax.plot(angles, values_loop, "o-", linewidth=2, color=color)
        
        if fill:
            ax.fill(angles, values_loop, alpha=0.25, color=color)
        
        # Set category labels
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        
        ax.set_title(title or "Radar Chart", fontweight="bold", fontsize=14, pad=20)
        
        return fig
    
    def radar_comparison(
        self,
        data: Dict[str, List[float]],
        categories: List[str],
        title: Optional[str] = None,
    ) -> plt.Figure:
        """Create a radar chart comparing multiple series.
        
        Args:
            data: Dictionary mapping series names to value lists
            categories: Category labels
            title: Chart title
        
        Returns:
            Matplotlib Figure object
        """
        n = len(categories)
        angles = [i / float(n) * 2 * np.pi for i in range(n)]
        angles += angles[:1]
        
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, polar=True)
        
        for idx, (name, values) in enumerate(data.items()):
            values_loop = list(values) + [values[0]]
            color = self.palette[idx % len(self.palette)]
            ax.plot(angles, values_loop, "o-", linewidth=2, label=name, color=color)
            ax.fill(angles, values_loop, alpha=0.1, color=color)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.0))
        
        ax.set_title(title or "Radar Comparison", fontweight="bold", fontsize=14, pad=20)
        
        return fig
    
    def pareto(
        self,
        data: pd.DataFrame,
        category_col: str,
        value_col: str,
        title: Optional[str] = None,
        top_n: int = 10,
        ax: Optional[plt.Axes] = None,
    ) -> plt.Figure:
        """Create a Pareto chart.
        
        Args:
            data: Input DataFrame
            category_col: Column for categories
            value_col: Column for values
            title: Chart title
            top_n: Number of top categories to show
            ax: Matplotlib axes
        
        Returns:
            Matplotlib Figure object
        """
        # Aggregate and sort data
        agg_data = data.groupby(category_col)[value_col].sum().nlargest(top_n).reset_index()
        agg_data.columns = [category_col, value_col]
        
        # Calculate cumulative percentage
        total = agg_data[value_col].sum()
        agg_data["cumulative_pct"] = agg_data[value_col].cumsum() / total * 100
        
        if ax is None:
            fig, ax1 = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.get_figure()
            ax1 = ax
        
        # Create bar chart
        bars = ax1.bar(
            agg_data[category_col],
            agg_data[value_col],
            color=self.palette[0],
            edgecolor="white",
        )
        
        ax1.set_xlabel(category_col)
        ax1.set_ylabel(value_col, color=self.palette[0])
        ax1.tick_params(axis="y", labelcolor=self.palette[0])
        plt.xticks(rotation=45, ha="right")
        
        # Create cumulative line on secondary axis
        ax2 = ax1.twinx()
        ax2.plot(
            agg_data[category_col],
            agg_data["cumulative_pct"],
            color=self.palette[1],
            marker="o",
            linewidth=2,
        )
        ax2.set_ylabel("Cumulative %", color=self.palette[1])
        ax2.tick_params(axis="y", labelcolor=self.palette[1])
        ax2.set_ylim(0, 110)
        
        # Add 80% reference line
        ax2.axhline(y=80, color="red", linestyle="--", alpha=0.5, label="80% threshold")
        
        ax1.set_title(title or f"Pareto Chart of {value_col}", fontweight="bold", fontsize=14)
        
        plt.tight_layout()
        return fig
    
    def heatmap(
        self,
        data: pd.DataFrame,
        title: Optional[str] = None,
        annot: bool = True,
        cmap: str = "RdYlBu_r",
        center: Optional[float] = None,
        fmt: str = ".2f",
        ax: Optional[plt.Axes] = None,
    ) -> plt.Figure:
        """Create a heatmap.
        
        Args:
            data: Input DataFrame (e.g., correlation matrix)
            title: Chart title
            annot: Show annotations
            cmap: Color map
            center: Center value for diverging colormap
            fmt: Annotation format string
            ax: Matplotlib axes
        
        Returns:
            Matplotlib Figure object
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.get_figure()
        
        sns.heatmap(
            data,
            annot=annot,
            cmap=cmap,
            center=center,
            fmt=fmt,
            linewidths=0.5,
            ax=ax,
            cbar_kws={"shrink": 0.8},
        )
        
        ax.set_title(title or "Heatmap", fontweight="bold", fontsize=14)
        
        plt.tight_layout()
        return fig
    
    def area(
        self,
        data: pd.DataFrame,
        x: str,
        y: Union[str, List[str]],
        title: Optional[str] = None,
        stacked: bool = True,
        alpha: float = 0.7,
        ax: Optional[plt.Axes] = None,
    ) -> plt.Figure:
        """Create an area chart.
        
        Args:
            data: Input DataFrame
            x: Column for x-axis
            y: Column(s) for y-axis
            title: Chart title
            stacked: Stack areas
            alpha: Transparency
            ax: Matplotlib axes
        
        Returns:
            Matplotlib Figure object
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.get_figure()
        
        if isinstance(y, str):
            y = [y]
        
        plot_data = data.set_index(x)[y]
        plot_data.plot.area(
            ax=ax,
            stacked=stacked,
            alpha=alpha,
            color=self.palette[:len(y)],
        )
        
        ax.set_title(title or "Area Chart", fontweight="bold", fontsize=14)
        ax.set_xlabel(x)
        ax.legend(loc="upper right")
        
        plt.tight_layout()
        return fig
    
    def stem(
        self,
        data: pd.DataFrame,
        column: str,
        title: Optional[str] = None,
        ax: Optional[plt.Axes] = None,
    ) -> plt.Figure:
        """Create a stem plot.
        
        Args:
            data: Input DataFrame
            column: Column to plot
            title: Chart title
            ax: Matplotlib axes
        
        Returns:
            Matplotlib Figure object
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.get_figure()
        
        values = data[column].values
        
        markerline, stemlines, baseline = ax.stem(
            range(len(values)),
            values,
            linefmt="-",
            markerfmt="o",
            basefmt="-",
        )
        
        plt.setp(stemlines, color=self.palette[0])
        plt.setp(markerline, color=self.palette[0])
        
        ax.set_title(title or f"Stem Plot of {column}", fontweight="bold", fontsize=14)
        ax.set_xlabel("Index")
        ax.set_ylabel(column)
        
        plt.tight_layout()
        return fig
    
    def doughnut(
        self,
        data: pd.DataFrame,
        values: str,
        names: str,
        title: Optional[str] = None,
        top_n: int = 7,
        width: float = 0.4,
        ax: Optional[plt.Axes] = None,
    ) -> plt.Figure:
        """Create a doughnut chart.
        
        Args:
            data: Input DataFrame
            values: Column for values
            names: Column for category names
            title: Chart title
            top_n: Number of top categories
            width: Width of the ring
            ax: Matplotlib axes
        
        Returns:
            Matplotlib Figure object
        """
        # Aggregate data
        agg_data = data.groupby(names)[values].sum().nlargest(top_n)
        
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 10))
        else:
            fig = ax.get_figure()
        
        wedges, texts, autotexts = ax.pie(
            agg_data.values,
            labels=agg_data.index,
            autopct="%1.1f%%",
            colors=self.palette[:len(agg_data)],
            wedgeprops={"width": width},
            startangle=90,
        )
        
        # Add center circle for doughnut effect
        centre_circle = plt.Circle((0, 0), 1 - width, fc="white")
        ax.add_artist(centre_circle)
        
        ax.set_title(title or f"Distribution of {values}", fontweight="bold", fontsize=14)
        
        return fig


# Convenience functions
def plot_radar(categories: List[str], values: List[float], **kwargs: Any) -> plt.Figure:
    """Create a radar chart (convenience function)."""
    advanced = AdvancedPlots()
    return advanced.radar(categories, values, **kwargs)


def plot_pareto(data: pd.DataFrame, category_col: str, value_col: str, **kwargs: Any) -> plt.Figure:
    """Create a Pareto chart (convenience function)."""
    advanced = AdvancedPlots()
    return advanced.pareto(data, category_col, value_col, **kwargs)


def plot_heatmap(data: pd.DataFrame, **kwargs: Any) -> plt.Figure:
    """Create a heatmap (convenience function)."""
    advanced = AdvancedPlots()
    return advanced.heatmap(data, **kwargs)
