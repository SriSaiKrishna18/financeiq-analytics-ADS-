"""
Classification evaluation utilities for Finance Intelligence.

This module provides evaluation metrics, confusion matrix visualization,
and ROC curve plotting for classification models.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize
import seaborn as sns


class ClassificationEvaluator:
    """Comprehensive classification model evaluator.
    
    Provides detailed evaluation metrics, confusion matrix,
    and ROC curve analysis for classification models.
    
    Example:
        >>> evaluator = ClassificationEvaluator(y_true, y_pred)
        >>> print(evaluator.get_report())
        >>> evaluator.plot_confusion_matrix()
    """
    
    def __init__(
        self,
        y_true: Union[np.ndarray, pd.Series],
        y_pred: Union[np.ndarray, pd.Series],
        y_proba: Optional[np.ndarray] = None,
        class_names: Optional[List[str]] = None,
    ) -> None:
        """Initialize ClassificationEvaluator.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (optional)
            class_names: Class label names
        """
        self.y_true = np.array(y_true)
        self.y_pred = np.array(y_pred)
        self.y_proba = y_proba
        
        self.classes = np.unique(np.concatenate([self.y_true, self.y_pred]))
        self.class_names = class_names or [str(c) for c in self.classes]
        
        self._confusion_matrix = confusion_matrix(self.y_true, self.y_pred)
    
    def get_report(self) -> str:
        """Get classification report.
        
        Returns:
            Formatted classification report string
        """
        return classification_report(
            self.y_true,
            self.y_pred,
            target_names=self.class_names,
            zero_division=0,
        )
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get evaluation metrics as dictionary.
        
        Returns:
            Dictionary with all metrics
        """
        from sklearn.metrics import (
            accuracy_score,
            precision_score,
            recall_score,
            f1_score,
        )
        
        metrics = {
            "accuracy": accuracy_score(self.y_true, self.y_pred),
            "precision_weighted": precision_score(
                self.y_true, self.y_pred, average="weighted", zero_division=0
            ),
            "recall_weighted": recall_score(
                self.y_true, self.y_pred, average="weighted", zero_division=0
            ),
            "f1_weighted": f1_score(
                self.y_true, self.y_pred, average="weighted", zero_division=0
            ),
            "precision_macro": precision_score(
                self.y_true, self.y_pred, average="macro", zero_division=0
            ),
            "recall_macro": recall_score(
                self.y_true, self.y_pred, average="macro", zero_division=0
            ),
            "f1_macro": f1_score(
                self.y_true, self.y_pred, average="macro", zero_division=0
            ),
        }
        
        # Add ROC AUC if probabilities are available
        if self.y_proba is not None and len(self.classes) == 2:
            metrics["roc_auc"] = roc_auc_score(self.y_true, self.y_proba[:, 1])
        
        return metrics
    
    def plot_confusion_matrix(
        self,
        normalize: bool = False,
        figsize: Tuple[int, int] = (10, 8),
        cmap: str = "Blues",
    ) -> plt.Figure:
        """Plot confusion matrix.
        
        Args:
            normalize: Normalize values (row-wise)
            figsize: Figure size
            cmap: Color map
        
        Returns:
            Matplotlib Figure
        """
        cm = self._confusion_matrix
        
        if normalize:
            cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
            cm = np.nan_to_num(cm)
            fmt = ".2%"
        else:
            fmt = "d"
        
        fig, ax = plt.subplots(figsize=figsize)
        
        sns.heatmap(
            cm,
            annot=True,
            fmt=fmt,
            cmap=cmap,
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            ax=ax,
        )
        
        ax.set_xlabel("Predicted Label", fontsize=12)
        ax.set_ylabel("True Label", fontsize=12)
        title = "Confusion Matrix" + (" (Normalized)" if normalize else "")
        ax.set_title(title, fontweight="bold", fontsize=14)
        
        plt.tight_layout()
        return fig
    
    def plot_roc_curve(
        self,
        figsize: Tuple[int, int] = (10, 8),
    ) -> plt.Figure:
        """Plot ROC curve(s).
        
        Args:
            figsize: Figure size
        
        Returns:
            Matplotlib Figure
        
        Raises:
            ValueError: If probabilities are not available
        """
        if self.y_proba is None:
            raise ValueError("Probabilities required for ROC curve")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        n_classes = len(self.classes)
        
        if n_classes == 2:
            # Binary classification
            fpr, tpr, _ = roc_curve(self.y_true, self.y_proba[:, 1])
            roc_auc = auc(fpr, tpr)
            
            ax.plot(
                fpr, tpr,
                lw=2,
                label=f"ROC curve (AUC = {roc_auc:.3f})"
            )
        else:
            # Multi-class: one-vs-rest
            y_true_bin = label_binarize(self.y_true, classes=self.classes)
            
            colors = plt.cm.get_cmap("tab10")(np.linspace(0, 1, n_classes))
            
            for i, (color, class_name) in enumerate(zip(colors, self.class_names)):
                fpr, tpr, _ = roc_curve(y_true_bin[:, i], self.y_proba[:, i])
                roc_auc = auc(fpr, tpr)
                
                ax.plot(
                    fpr, tpr,
                    color=color,
                    lw=2,
                    label=f"{class_name} (AUC = {roc_auc:.3f})"
                )
        
        # Reference line
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title("ROC Curve", fontweight="bold", fontsize=14)
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig


# Convenience functions
def plot_confusion_matrix(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
    **kwargs
) -> plt.Figure:
    """Plot confusion matrix (convenience function)."""
    evaluator = ClassificationEvaluator(y_true, y_pred)
    return evaluator.plot_confusion_matrix(**kwargs)


def plot_roc_curve(
    y_true: Union[np.ndarray, pd.Series],
    y_proba: np.ndarray,
    **kwargs
) -> plt.Figure:
    """Plot ROC curve (convenience function)."""
    y_pred = np.argmax(y_proba, axis=1)
    evaluator = ClassificationEvaluator(y_true, y_pred, y_proba=y_proba)
    return evaluator.plot_roc_curve(**kwargs)
