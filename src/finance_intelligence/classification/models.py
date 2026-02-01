"""
Classification models for Finance Intelligence.

This module provides classification models including Decision Tree
and Naive Bayes with model comparison utilities.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)
import logging


logger = logging.getLogger(__name__)


@dataclass
class ClassificationResult:
    """Container for classification results.
    
    Attributes:
        accuracy: Model accuracy score
        precision: Weighted precision score
        recall: Weighted recall score
        f1: Weighted F1 score
        predictions: Predicted labels
        model_name: Name of the model
        cv_scores: Cross-validation scores if computed
    """
    accuracy: float
    precision: float
    recall: float
    f1: float
    predictions: np.ndarray
    model_name: str = "model"
    cv_scores: Optional[np.ndarray] = None
    
    def summary(self) -> Dict[str, Any]:
        """Get summary of results."""
        summary = {
            "model": self.model_name,
            "accuracy": round(self.accuracy, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1_score": round(self.f1, 4),
        }
        if self.cv_scores is not None:
            summary["cv_mean"] = round(self.cv_scores.mean(), 4)
            summary["cv_std"] = round(self.cv_scores.std(), 4)
        return summary


class BaseClassifier(ABC):
    """Abstract base class for classifiers."""
    
    @abstractmethod
    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
    ) -> "BaseClassifier":
        """Fit the classifier."""
        pass
    
    @abstractmethod
    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Make predictions."""
        pass
    
    @abstractmethod
    def evaluate(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
    ) -> ClassificationResult:
        """Evaluate the classifier."""
        pass


class DecisionTreeModel(BaseClassifier):
    """Decision Tree classifier with visualization.
    
    Provides a Decision Tree classifier with tree visualization,
    feature importance analysis, and evaluation utilities.
    
    Example:
        >>> model = DecisionTreeModel(max_depth=5)
        >>> model.fit(X_train, y_train)
        >>> result = model.evaluate(X_test, y_test)
        >>> model.plot_tree()
    """
    
    def __init__(
        self,
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        criterion: str = "gini",
        random_state: int = 42,
    ) -> None:
        """Initialize DecisionTreeModel.
        
        Args:
            max_depth: Maximum depth of the tree
            min_samples_split: Minimum samples required to split
            min_samples_leaf: Minimum samples in a leaf
            criterion: Split criterion ('gini' or 'entropy')
            random_state: Random seed
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.criterion = criterion
        self.random_state = random_state
        
        self._model: Optional[DecisionTreeClassifier] = None
        self._label_encoder: Optional[LabelEncoder] = None
        self._feature_names: List[str] = []
        self._classes: np.ndarray = np.array([])
    
    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
    ) -> "DecisionTreeModel":
        """Fit the decision tree.
        
        Args:
            X: Features
            y: Target labels
        
        Returns:
            Self for method chaining
        """
        if isinstance(X, pd.DataFrame):
            self._feature_names = list(X.columns)
            X = X.values
        
        # Encode labels if needed
        if isinstance(y, pd.Series):
            y = y.values
        
        if y.dtype == object:
            self._label_encoder = LabelEncoder()
            y = self._label_encoder.fit_transform(y)
        
        self._model = DecisionTreeClassifier(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            criterion=self.criterion,
            random_state=self.random_state,
        )
        self._model.fit(X, y)
        self._classes = self._model.classes_
        
        logger.info(f"Decision Tree fitted with depth {self._model.get_depth()}")
        
        return self
    
    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Make predictions.
        
        Args:
            X: Features
        
        Returns:
            Predicted labels
        """
        if self._model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        predictions = self._model.predict(X)
        
        if self._label_encoder:
            predictions = self._label_encoder.inverse_transform(predictions)
        
        return predictions
    
    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Get prediction probabilities.
        
        Args:
            X: Features
        
        Returns:
            Probability matrix
        """
        if self._model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        return self._model.predict_proba(X)
    
    def evaluate(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        cv: int = 0,
    ) -> ClassificationResult:
        """Evaluate the classifier.
        
        Args:
            X: Features
            y: True labels
            cv: Number of cross-validation folds (0 to skip)
        
        Returns:
            ClassificationResult with metrics
        """
        predictions = self.predict(X)
        
        if isinstance(y, pd.Series):
            y = y.values
        
        result = ClassificationResult(
            accuracy=accuracy_score(y, predictions),
            precision=precision_score(y, predictions, average="weighted", zero_division=0),
            recall=recall_score(y, predictions, average="weighted", zero_division=0),
            f1=f1_score(y, predictions, average="weighted", zero_division=0),
            predictions=predictions,
            model_name="Decision Tree",
        )
        
        if cv > 0:
            if isinstance(X, pd.DataFrame):
                X_cv = X.values
            else:
                X_cv = X
            if self._label_encoder:
                y_cv = self._label_encoder.transform(y)
            else:
                y_cv = y
            result.cv_scores = cross_val_score(self._model, X_cv, y_cv, cv=cv)
        
        return result
    
    def plot_tree(
        self,
        figsize: Tuple[int, int] = (20, 10),
        max_depth: Optional[int] = 3,
    ) -> plt.Figure:
        """Visualize the decision tree.
        
        Args:
            figsize: Figure size
            max_depth: Maximum depth to show
        
        Returns:
            Matplotlib Figure
        """
        if self._model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        class_names = None
        if self._label_encoder:
            class_names = list(self._label_encoder.classes_)
        
        plot_tree(
            self._model,
            ax=ax,
            feature_names=self._feature_names if self._feature_names else None,
            class_names=class_names,
            filled=True,
            rounded=True,
            max_depth=max_depth,
            fontsize=10,
        )
        
        ax.set_title("Decision Tree Visualization", fontweight="bold", fontsize=14)
        
        return fig
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance scores.
        
        Returns:
            DataFrame with feature importances
        """
        if self._model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        importance = pd.DataFrame({
            "feature": self._feature_names or [f"feature_{i}" for i in range(len(self._model.feature_importances_))],
            "importance": self._model.feature_importances_,
        }).sort_values("importance", ascending=False)
        
        return importance


class NaiveBayesModel(BaseClassifier):
    """Naive Bayes classifier.
    
    Provides Gaussian Naive Bayes classifier with evaluation utilities.
    
    Example:
        >>> model = NaiveBayesModel()
        >>> model.fit(X_train, y_train)
        >>> result = model.evaluate(X_test, y_test)
    """
    
    def __init__(self) -> None:
        """Initialize NaiveBayesModel."""
        self._model: Optional[GaussianNB] = None
        self._label_encoder: Optional[LabelEncoder] = None
    
    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
    ) -> "NaiveBayesModel":
        """Fit the Naive Bayes model.
        
        Args:
            X: Features
            y: Target labels
        
        Returns:
            Self for method chaining
        """
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        if isinstance(y, pd.Series):
            y = y.values
        
        if y.dtype == object:
            self._label_encoder = LabelEncoder()
            y = self._label_encoder.fit_transform(y)
        
        self._model = GaussianNB()
        self._model.fit(X, y)
        
        logger.info("Naive Bayes model fitted")
        
        return self
    
    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Make predictions.
        
        Args:
            X: Features
        
        Returns:
            Predicted labels
        """
        if self._model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        predictions = self._model.predict(X)
        
        if self._label_encoder:
            predictions = self._label_encoder.inverse_transform(predictions)
        
        return predictions
    
    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Get prediction probabilities."""
        if self._model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        return self._model.predict_proba(X)
    
    def evaluate(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        cv: int = 0,
    ) -> ClassificationResult:
        """Evaluate the classifier."""
        predictions = self.predict(X)
        
        if isinstance(y, pd.Series):
            y = y.values
        
        result = ClassificationResult(
            accuracy=accuracy_score(y, predictions),
            precision=precision_score(y, predictions, average="weighted", zero_division=0),
            recall=recall_score(y, predictions, average="weighted", zero_division=0),
            f1=f1_score(y, predictions, average="weighted", zero_division=0),
            predictions=predictions,
            model_name="Naive Bayes",
        )
        
        if cv > 0:
            if isinstance(X, pd.DataFrame):
                X_cv = X.values
            else:
                X_cv = X
            if self._label_encoder:
                y_cv = self._label_encoder.transform(y)
            else:
                y_cv = y
            result.cv_scores = cross_val_score(self._model, X_cv, y_cv, cv=cv)
        
        return result


class ModelComparison:
    """Compare multiple classification models.
    
    Provides utilities for comparing model performance and
    selecting the best model.
    
    Example:
        >>> comparison = ModelComparison()
        >>> comparison.add_model("Decision Tree", DecisionTreeModel())
        >>> comparison.add_model("Naive Bayes", NaiveBayesModel())
        >>> results = comparison.run(X_train, X_test, y_train, y_test)
    """
    
    def __init__(self) -> None:
        """Initialize ModelComparison."""
        self._models: Dict[str, BaseClassifier] = {}
        self._results: Dict[str, ClassificationResult] = {}
    
    def add_model(self, name: str, model: BaseClassifier) -> "ModelComparison":
        """Add a model to compare.
        
        Args:
            name: Model name
            model: Model instance
        
        Returns:
            Self for method chaining
        """
        self._models[name] = model
        return self
    
    def run(
        self,
        X_train: Union[pd.DataFrame, np.ndarray],
        X_test: Union[pd.DataFrame, np.ndarray],
        y_train: Union[pd.Series, np.ndarray],
        y_test: Union[pd.Series, np.ndarray],
        cv: int = 5,
    ) -> pd.DataFrame:
        """Run comparison on all models.
        
        Args:
            X_train: Training features
            X_test: Test features
            y_train: Training labels
            y_test: Test labels
            cv: Cross-validation folds
        
        Returns:
            DataFrame with comparison results
        """
        results_list = []
        
        for name, model in self._models.items():
            logger.info(f"Training and evaluating {name}...")
            model.fit(X_train, y_train)
            result = model.evaluate(X_test, y_test, cv=cv)
            self._results[name] = result
            results_list.append(result.summary())
        
        return pd.DataFrame(results_list)
    
    def get_best_model(self, metric: str = "accuracy") -> Tuple[str, BaseClassifier]:
        """Get the best performing model.
        
        Args:
            metric: Metric to use for comparison
        
        Returns:
            Tuple of (model name, model instance)
        """
        if not self._results:
            raise ValueError("No results. Run comparison first.")
        
        best_name = max(
            self._results.keys(),
            key=lambda x: getattr(self._results[x], metric, 0)
        )
        
        return best_name, self._models[best_name]
    
    def plot_comparison(
        self,
        figsize: Tuple[int, int] = (12, 6),
    ) -> plt.Figure:
        """Plot model comparison.
        
        Args:
            figsize: Figure size
        
        Returns:
            Matplotlib Figure
        """
        if not self._results:
            raise ValueError("No results. Run comparison first.")
        
        metrics = ["accuracy", "precision", "recall", "f1"]
        model_names = list(self._results.keys())
        
        fig, ax = plt.subplots(figsize=figsize)
        
        x = np.arange(len(metrics))
        width = 0.8 / len(model_names)
        
        for i, name in enumerate(model_names):
            result = self._results[name]
            values = [result.accuracy, result.precision, result.recall, result.f1]
            ax.bar(x + i * width, values, width, label=name)
        
        ax.set_xlabel("Metric")
        ax.set_ylabel("Score")
        ax.set_title("Model Comparison", fontweight="bold")
        ax.set_xticks(x + width * (len(model_names) - 1) / 2)
        ax.set_xticklabels(metrics)
        ax.legend()
        ax.set_ylim(0, 1.1)
        ax.grid(axis="y", alpha=0.3)
        
        plt.tight_layout()
        return fig
