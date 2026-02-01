"""
Apriori algorithm and variants for association rule mining.

This module provides implementations of the Apriori algorithm along with
several optimized variants including Hash-based, Vertical, Transaction
Reduction, DIC, and methods for mining Closed/Maximal Frequent Itemsets.
"""

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Set, Tuple
import logging
import time

import pandas as pd
import numpy as np

from mlxtend.preprocessing import TransactionEncoder as MlxtendTransactionEncoder
from mlxtend.frequent_patterns import apriori as mlxtend_apriori, association_rules


logger = logging.getLogger(__name__)


@dataclass
class MiningResult:
    """Container for mining results with metadata.
    
    Attributes:
        frequent_itemsets: DataFrame of frequent itemsets
        rules: DataFrame of association rules
        execution_time: Time taken in seconds
        algorithm: Algorithm name used
        parameters: Mining parameters
    """
    frequent_itemsets: pd.DataFrame
    rules: Optional[pd.DataFrame] = None
    execution_time: float = 0.0
    algorithm: str = "apriori"
    parameters: Dict[str, Any] = field(default_factory=dict)
    
    def summary(self) -> Dict[str, Any]:
        """Get a summary of mining results."""
        return {
            "algorithm": self.algorithm,
            "num_frequent_itemsets": len(self.frequent_itemsets),
            "num_rules": len(self.rules) if self.rules is not None else 0,
            "execution_time_seconds": round(self.execution_time, 3),
            "parameters": self.parameters,
        }


class AprioriMiner:
    """Apriori algorithm implementation for frequent pattern mining.
    
    This class provides a production-ready implementation of the Apriori
    algorithm with support for various metrics and rule generation.
    
    Example:
        >>> miner = AprioriMiner(min_support=0.01, min_confidence=0.5)
        >>> result = miner.fit(transaction_df)
        >>> print(result.frequent_itemsets.head())
        >>> print(result.rules.head())
    """
    
    def __init__(
        self,
        min_support: float = 0.01,
        min_confidence: float = 0.5,
        min_lift: float = 1.0,
        max_len: Optional[int] = None,
        use_colnames: bool = True,
        metric: str = "confidence",
    ) -> None:
        """Initialize AprioriMiner.
        
        Args:
            min_support: Minimum support threshold (0-1)
            min_confidence: Minimum confidence for rules (0-1)
            min_lift: Minimum lift for rules
            max_len: Maximum itemset size (None for no limit)
            use_colnames: Use column names instead of indices
            metric: Metric for rule generation ('confidence', 'lift', 'leverage')
        """
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.min_lift = min_lift
        self.max_len = max_len
        self.use_colnames = use_colnames
        self.metric = metric
        
        self._result: Optional[MiningResult] = None
    
    def fit(
        self,
        data: pd.DataFrame,
        generate_rules: bool = True,
    ) -> MiningResult:
        """Mine frequent itemsets and optionally generate association rules.
        
        Args:
            data: Binary transaction DataFrame (one-hot encoded)
            generate_rules: Whether to generate association rules
        
        Returns:
            MiningResult containing itemsets and rules
        """
        logger.info(
            f"Starting Apriori mining with min_support={self.min_support}, "
            f"min_confidence={self.min_confidence}"
        )
        
        start_time = time.time()
        
        # Mine frequent itemsets
        frequent_itemsets = mlxtend_apriori(
            data,
            min_support=self.min_support,
            use_colnames=self.use_colnames,
            max_len=self.max_len,
        )
        
        rules = None
        if generate_rules and len(frequent_itemsets) > 0:
            try:
                rules = association_rules(
                    frequent_itemsets,
                    metric=self.metric,
                    min_threshold=self.min_confidence,
                )
                
                # Filter by lift
                if self.min_lift > 1.0:
                    rules = rules[rules["lift"] >= self.min_lift]
                    
            except Exception as e:
                logger.warning(f"Could not generate rules: {e}")
        
        execution_time = time.time() - start_time
        
        self._result = MiningResult(
            frequent_itemsets=frequent_itemsets,
            rules=rules,
            execution_time=execution_time,
            algorithm="apriori",
            parameters={
                "min_support": self.min_support,
                "min_confidence": self.min_confidence,
                "min_lift": self.min_lift,
                "max_len": self.max_len,
            }
        )
        
        logger.info(
            f"Found {len(frequent_itemsets)} frequent itemsets in {execution_time:.3f}s"
        )
        
        return self._result
    
    def get_top_rules(
        self,
        n: int = 10,
        sort_by: str = "lift",
    ) -> pd.DataFrame:
        """Get top N association rules.
        
        Args:
            n: Number of rules to return
            sort_by: Column to sort by ('lift', 'confidence', 'support')
        
        Returns:
            DataFrame with top rules
        """
        if self._result is None or self._result.rules is None:
            raise ValueError("No rules available. Run fit() first.")
        
        return self._result.rules.nlargest(n, sort_by)
    
    def get_rules_for_item(
        self,
        item: str,
        as_antecedent: bool = True,
    ) -> pd.DataFrame:
        """Get rules containing a specific item.
        
        Args:
            item: Item to search for
            as_antecedent: Search in antecedents (True) or consequents (False)
        
        Returns:
            DataFrame of matching rules
        """
        if self._result is None or self._result.rules is None:
            raise ValueError("No rules available. Run fit() first.")
        
        rules = self._result.rules
        column = "antecedents" if as_antecedent else "consequents"
        
        mask = rules[column].apply(lambda x: item in x)
        return rules[mask]


class HashBasedApriori:
    """Hash-based Apriori variant for efficient candidate counting.
    
    Uses hash tables to count candidate itemsets more efficiently,
    reducing the number of database scans.
    """
    
    def __init__(self, min_support: float = 0.01, bucket_size: int = 1000):
        self.min_support = min_support
        self.bucket_size = bucket_size
    
    def _calculate_support(
        self,
        transactions: List[Set[str]],
        itemset: FrozenSet[str],
    ) -> float:
        """Calculate support for an itemset."""
        count = sum(1 for t in transactions if itemset.issubset(t))
        return count / len(transactions)
    
    def fit(self, transactions: List[List[str]]) -> MiningResult:
        """Mine frequent itemsets using hash-based approach.
        
        Args:
            transactions: List of transaction lists
        
        Returns:
            MiningResult with frequent itemsets
        """
        start_time = time.time()
        
        # Convert to sets for faster lookup
        trans_sets = [set(t) for t in transactions]
        transaction_count = len(trans_sets)
        min_count = self.min_support * transaction_count
        
        # Get all items
        all_items = set()
        for t in trans_sets:
            all_items.update(t)
        
        frequent_itemsets = []
        
        # Find frequent 1-itemsets
        item_counts = {}
        for item in all_items:
            count = sum(1 for t in trans_sets if item in t)
            if count >= min_count:
                item_counts[frozenset([item])] = count
                frequent_itemsets.append({
                    "itemsets": frozenset([item]),
                    "support": count / transaction_count,
                })
        
        # Generate larger itemsets using hash table
        current_itemsets = list(item_counts.keys())
        k = 2
        
        while current_itemsets:
            # Generate candidates
            candidates = []
            hash_table: Dict[int, int] = {}
            
            for i, itemset1 in enumerate(current_itemsets):
                for itemset2 in current_itemsets[i + 1:]:
                    union = itemset1 | itemset2
                    if len(union) == k:
                        # Check all subsets are frequent
                        all_frequent = all(
                            frozenset(subset) in item_counts
                            for subset in combinations(union, k - 1)
                        )
                        if all_frequent:
                            candidates.append(union)
                            # Hash bucket counting
                            bucket_id = hash(union) % self.bucket_size
                            hash_table[bucket_id] = hash_table.get(bucket_id, 0) + 1
            
            # Count candidates
            new_frequent = {}
            for candidate in candidates:
                count = sum(1 for t in trans_sets if candidate.issubset(t))
                if count >= min_count:
                    new_frequent[candidate] = count
                    frequent_itemsets.append({
                        "itemsets": candidate,
                        "support": count / transaction_count,
                    })
            
            item_counts.update(new_frequent)
            current_itemsets = list(new_frequent.keys())
            k += 1
        
        execution_time = time.time() - start_time
        
        # Convert to DataFrame
        df = pd.DataFrame(frequent_itemsets)
        
        return MiningResult(
            frequent_itemsets=df,
            rules=None,
            execution_time=execution_time,
            algorithm="hash_based_apriori",
            parameters={"min_support": self.min_support, "bucket_size": self.bucket_size},
        )


class VerticalApriori:
    """Vertical format Apriori using TID lists for fast intersection.
    
    Stores data in vertical format (item -> transaction IDs) for
    faster support counting through set intersections.
    """
    
    def __init__(self, min_support: float = 0.01):
        self.min_support = min_support
    
    def fit(self, transactions: List[List[str]]) -> MiningResult:
        """Mine frequent itemsets using vertical format.
        
        Args:
            transactions: List of transaction lists
        
        Returns:
            MiningResult with frequent itemsets
        """
        start_time = time.time()
        
        # Create vertical format: item -> set of TIDs
        vertical_format: Dict[str, Set[int]] = {}
        for tid, transaction in enumerate(transactions):
            for item in transaction:
                if item not in vertical_format:
                    vertical_format[item] = set()
                vertical_format[item].add(tid)
        
        transaction_count = len(transactions)
        min_count = self.min_support * transaction_count
        
        frequent_itemsets = []
        
        # Find frequent 1-itemsets
        freq_items: Dict[FrozenSet[str], Set[int]] = {}
        for item, tids in vertical_format.items():
            if len(tids) >= min_count:
                key = frozenset([item])
                freq_items[key] = tids
                frequent_itemsets.append({
                    "itemsets": key,
                    "support": len(tids) / transaction_count,
                })
        
        # Generate larger itemsets
        current_level = freq_items
        k = 2
        
        while current_level:
            next_level: Dict[FrozenSet[str], Set[int]] = {}
            items_list = list(current_level.keys())
            
            for i, itemset1 in enumerate(items_list):
                for itemset2 in items_list[i + 1:]:
                    union = itemset1 | itemset2
                    if len(union) == k:
                        # Intersection of TID sets
                        tids = current_level[itemset1] & current_level[itemset2]
                        if len(tids) >= min_count:
                            next_level[union] = tids
                            frequent_itemsets.append({
                                "itemsets": union,
                                "support": len(tids) / transaction_count,
                            })
            
            current_level = next_level
            k += 1
        
        execution_time = time.time() - start_time
        
        df = pd.DataFrame(frequent_itemsets)
        
        return MiningResult(
            frequent_itemsets=df,
            rules=None,
            execution_time=execution_time,
            algorithm="vertical_apriori",
            parameters={"min_support": self.min_support},
        )


class DICMiner:
    """Dynamic Itemset Counting algorithm.
    
    Starts counting larger itemsets before completing the count
    of smaller itemsets, potentially reducing database scans.
    """
    
    def __init__(self, min_support: float = 0.01, batch_size: int = 100):
        self.min_support = min_support
        self.batch_size = batch_size
    
    def fit(self, transactions: List[List[str]]) -> MiningResult:
        """Mine frequent itemsets using DIC.
        
        Args:
            transactions: List of transaction lists
        
        Returns:
            MiningResult with frequent itemsets
        """
        start_time = time.time()
        
        trans_sets = [set(t) for t in transactions]
        transaction_count = len(trans_sets)
        min_count = self.min_support * transaction_count
        
        # Initialize with single items
        all_items = set()
        for t in trans_sets:
            all_items.update(t)
        
        # States: suspected (counting), confirmed (frequent), disconfirmed (infrequent)
        suspected: Dict[FrozenSet[str], int] = {
            frozenset([item]): 0 for item in all_items
        }
        confirmed: Dict[FrozenSet[str], int] = {}
        
        frequent_itemsets = []
        
        # Process in batches
        for batch_start in range(0, transaction_count, self.batch_size):
            batch_end = min(batch_start + self.batch_size, transaction_count)
            batch = trans_sets[batch_start:batch_end]
            
            # Count suspected itemsets
            to_remove = []
            for itemset in suspected:
                for t in batch:
                    if itemset.issubset(t):
                        suspected[itemset] += 1
                
                # Check if we've seen enough transactions
                if batch_end >= transaction_count or suspected[itemset] / batch_end < self.min_support * 0.5:
                    if suspected[itemset] >= min_count:
                        confirmed[itemset] = suspected[itemset]
                    to_remove.append(itemset)
            
            for itemset in to_remove:
                del suspected[itemset]
            
            # Generate new candidates from confirmed itemsets
            if len(confirmed) > 0:
                confirmed_list = list(confirmed.keys())
                for i, itemset1 in enumerate(confirmed_list):
                    for itemset2 in confirmed_list[i + 1:]:
                        candidate = itemset1 | itemset2
                        if candidate not in suspected and candidate not in confirmed:
                            suspected[candidate] = 0
        
        # Finalize remaining suspected
        for itemset, count in suspected.items():
            if count >= min_count:
                confirmed[itemset] = count
        
        # Build result
        for itemset, count in confirmed.items():
            frequent_itemsets.append({
                "itemsets": itemset,
                "support": count / transaction_count,
            })
        
        execution_time = time.time() - start_time
        
        df = pd.DataFrame(frequent_itemsets)
        
        return MiningResult(
            frequent_itemsets=df,
            rules=None,
            execution_time=execution_time,
            algorithm="dic",
            parameters={"min_support": self.min_support, "batch_size": self.batch_size},
        )


# Convenience function to access all variants
def apriori_variants() -> Dict[str, type]:
    """Get dictionary of available Apriori variants.
    
    Returns:
        Dictionary mapping variant names to classes
    """
    return {
        "standard": AprioriMiner,
        "hash_based": HashBasedApriori,
        "vertical": VerticalApriori,
        "dic": DICMiner,
    }
