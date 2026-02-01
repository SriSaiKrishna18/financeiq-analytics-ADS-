"""
Pattern analysis utilities for association rule mining.

This module provides utilities for encoding transactions, analyzing
patterns, and computing various metrics for association rules.
"""

from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple
import logging

import pandas as pd
import numpy as np
from mlxtend.preprocessing import TransactionEncoder as MlxtendTransactionEncoder


logger = logging.getLogger(__name__)


class TransactionEncoder:
    """Encode transactions into binary matrix format.
    
    Converts transaction lists (e.g., shopping baskets) into a binary
    DataFrame suitable for association rule mining algorithms.
    
    Example:
        >>> encoder = TransactionEncoder()
        >>> transactions = [['bread', 'milk'], ['bread', 'eggs'], ['milk', 'eggs']]
        >>> df = encoder.fit_transform(transactions)
        >>> print(df)
           bread  eggs  milk
        0   True False  True
        1   True  True False
        2  False  True  True
    """
    
    def __init__(self) -> None:
        """Initialize TransactionEncoder."""
        self._encoder: Optional[MlxtendTransactionEncoder] = None
        self._columns: List[str] = []
    
    def fit(self, transactions: List[List[str]]) -> "TransactionEncoder":
        """Fit encoder to transaction data.
        
        Args:
            transactions: List of transaction lists
        
        Returns:
            Self for method chaining
        """
        self._encoder = MlxtendTransactionEncoder()
        self._encoder.fit(transactions)
        self._columns = list(self._encoder.columns_)
        return self
    
    def transform(self, transactions: List[List[str]]) -> pd.DataFrame:
        """Transform transactions to binary DataFrame.
        
        Args:
            transactions: List of transaction lists
        
        Returns:
            Binary DataFrame
        """
        if self._encoder is None:
            raise ValueError("Encoder not fitted. Call fit() first.")
        
        array = self._encoder.transform(transactions)
        return pd.DataFrame(array, columns=self._columns)
    
    def fit_transform(self, transactions: List[List[str]]) -> pd.DataFrame:
        """Fit and transform in one step.
        
        Args:
            transactions: List of transaction lists
        
        Returns:
            Binary DataFrame
        """
        return self.fit(transactions).transform(transactions)
    
    def inverse_transform(self, df: pd.DataFrame) -> List[List[str]]:
        """Convert binary DataFrame back to transaction lists.
        
        Args:
            df: Binary DataFrame
        
        Returns:
            List of transaction lists
        """
        transactions = []
        for _, row in df.iterrows():
            transaction = [col for col in df.columns if row[col]]
            transactions.append(transaction)
        return transactions
    
    @property
    def columns(self) -> List[str]:
        """Get encoded column names."""
        return self._columns


class PatternAnalyzer:
    """Analyze patterns and association rules.
    
    Provides methods for analyzing frequent patterns, computing
    various metrics, and generating insights from mining results.
    
    Example:
        >>> analyzer = PatternAnalyzer()
        >>> stats = analyzer.compute_item_statistics(transactions)
        >>> print(stats['most_frequent'])
    """
    
    def __init__(self) -> None:
        """Initialize PatternAnalyzer."""
        pass
    
    def compute_item_statistics(
        self,
        transactions: List[List[str]],
    ) -> Dict[str, Any]:
        """Compute basic statistics for items in transactions.
        
        Args:
            transactions: List of transaction lists
        
        Returns:
            Dictionary with item statistics
        """
        # Flatten and count items
        all_items = [item for trans in transactions for item in trans]
        item_counts = Counter(all_items)
        
        total_transactions = len(transactions)
        
        # Compute statistics
        item_frequencies = {
            item: count / total_transactions
            for item, count in item_counts.items()
        }
        
        most_frequent = item_counts.most_common(10)
        least_frequent = item_counts.most_common()[:-11:-1]
        
        return {
            "total_transactions": total_transactions,
            "unique_items": len(item_counts),
            "item_counts": dict(item_counts),
            "item_frequencies": item_frequencies,
            "most_frequent": most_frequent,
            "least_frequent": least_frequent,
            "avg_transaction_size": np.mean([len(t) for t in transactions]),
            "max_transaction_size": max(len(t) for t in transactions),
            "min_transaction_size": min(len(t) for t in transactions),
        }
    
    def rule_metrics(
        self,
        rules: pd.DataFrame,
    ) -> Dict[str, Any]:
        """Compute aggregate metrics for rules.
        
        Args:
            rules: DataFrame of association rules
        
        Returns:
            Dictionary with metric summaries
        """
        if len(rules) == 0:
            return {"error": "No rules to analyze"}
        
        return {
            "num_rules": len(rules),
            "avg_confidence": rules["confidence"].mean(),
            "avg_lift": rules["lift"].mean(),
            "avg_support": rules["support"].mean(),
            "max_confidence": rules["confidence"].max(),
            "max_lift": rules["lift"].max(),
            "confidence_distribution": {
                "25%": rules["confidence"].quantile(0.25),
                "50%": rules["confidence"].quantile(0.50),
                "75%": rules["confidence"].quantile(0.75),
            },
            "lift_distribution": {
                "25%": rules["lift"].quantile(0.25),
                "50%": rules["lift"].quantile(0.50),
                "75%": rules["lift"].quantile(0.75),
            },
        }
    
    def find_interesting_rules(
        self,
        rules: pd.DataFrame,
        min_confidence: float = 0.8,
        min_lift: float = 2.0,
    ) -> pd.DataFrame:
        """Find particularly interesting rules.
        
        Args:
            rules: DataFrame of association rules
            min_confidence: Minimum confidence threshold
            min_lift: Minimum lift threshold
        
        Returns:
            DataFrame with interesting rules
        """
        mask = (rules["confidence"] >= min_confidence) & (rules["lift"] >= min_lift)
        return rules[mask].sort_values("lift", ascending=False)
    
    def compute_conviction(
        self,
        rules: pd.DataFrame,
    ) -> pd.DataFrame:
        """Add conviction metric to rules.
        
        Conviction measures the degree to which the consequent
        depends on the antecedent.
        
        Args:
            rules: DataFrame of association rules
        
        Returns:
            DataFrame with conviction column added
        """
        result = rules.copy()
        
        # conviction = (1 - support(consequent)) / (1 - confidence)
        # Handle edge cases
        result["conviction"] = np.where(
            result["confidence"] < 1,
            (1 - result["consequent support"]) / (1 - result["confidence"]),
            np.inf
        )
        
        return result
    
    def compute_leverage(
        self,
        rules: pd.DataFrame,
    ) -> pd.DataFrame:
        """Add leverage metric to rules.
        
        Leverage measures the difference between observed and
        expected support under independence.
        
        Args:
            rules: DataFrame of association rules
        
        Returns:
            DataFrame with leverage column added
        """
        result = rules.copy()
        
        # leverage = support - antecedent_support * consequent_support
        if "antecedent support" in result.columns:
            result["leverage"] = (
                result["support"] -
                result["antecedent support"] * result["consequent support"]
            )
        
        return result
    
    def group_rules_by_consequent(
        self,
        rules: pd.DataFrame,
    ) -> Dict[str, pd.DataFrame]:
        """Group rules by their consequent.
        
        Args:
            rules: DataFrame of association rules
        
        Returns:
            Dictionary mapping consequent to rules DataFrame
        """
        grouped = {}
        
        for _, rule in rules.iterrows():
            consequent = tuple(sorted(rule["consequents"]))
            key = str(consequent)
            
            if key not in grouped:
                grouped[key] = []
            grouped[key].append(rule)
        
        return {k: pd.DataFrame(v) for k, v in grouped.items()}
    
    def create_rule_summary(
        self,
        rules: pd.DataFrame,
        top_n: int = 10,
    ) -> str:
        """Create a human-readable summary of top rules.
        
        Args:
            rules: DataFrame of association rules
            top_n: Number of top rules to include
        
        Returns:
            Formatted string summary
        """
        summary_lines = ["=" * 60, "ASSOCIATION RULES SUMMARY", "=" * 60, ""]
        
        summary_lines.append(f"Total rules found: {len(rules)}")
        summary_lines.append(f"Average confidence: {rules['confidence'].mean():.2%}")
        summary_lines.append(f"Average lift: {rules['lift'].mean():.2f}")
        summary_lines.append("")
        summary_lines.append(f"Top {top_n} rules by lift:")
        summary_lines.append("-" * 60)
        
        top_rules = rules.nlargest(top_n, "lift")
        
        for idx, (_, rule) in enumerate(top_rules.iterrows(), 1):
            antecedents = ", ".join(sorted(rule["antecedents"]))
            consequents = ", ".join(sorted(rule["consequents"]))
            
            summary_lines.append(
                f"{idx}. {antecedents} => {consequents}"
            )
            summary_lines.append(
                f"   Support: {rule['support']:.3f}, "
                f"Confidence: {rule['confidence']:.2%}, "
                f"Lift: {rule['lift']:.2f}"
            )
            summary_lines.append("")
        
        return "\n".join(summary_lines)
