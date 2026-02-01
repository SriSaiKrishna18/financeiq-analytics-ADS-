"""
FP-Growth algorithm implementation for efficient pattern mining.

This module provides the FP-Growth algorithm which is generally faster
than Apriori for large datasets due to its compact data structure.
"""

from typing import Any, Dict, List, Optional
import logging
import time

import pandas as pd

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth as mlxtend_fpgrowth, association_rules

from finance_intelligence.mining.apriori import MiningResult


logger = logging.getLogger(__name__)


class FPGrowthMiner:
    """FP-Growth algorithm for efficient frequent pattern mining.
    
    FP-Growth uses a compact data structure (FP-tree) to store transactions,
    mining patterns without candidate generation, making it faster than
    Apriori for large datasets.
    
    Example:
        >>> miner = FPGrowthMiner(min_support=0.01)
        >>> result = miner.fit(transaction_df)
        >>> print(result.frequent_itemsets.head())
    """
    
    def __init__(
        self,
        min_support: float = 0.01,
        min_confidence: float = 0.5,
        min_lift: float = 1.0,
        max_len: Optional[int] = None,
        use_colnames: bool = True,
    ) -> None:
        """Initialize FPGrowthMiner.
        
        Args:
            min_support: Minimum support threshold (0-1)
            min_confidence: Minimum confidence for rules (0-1)
            min_lift: Minimum lift for rules
            max_len: Maximum itemset size
            use_colnames: Use column names instead of indices
        """
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.min_lift = min_lift
        self.max_len = max_len
        self.use_colnames = use_colnames
        
        self._result: Optional[MiningResult] = None
    
    def fit(
        self,
        data: pd.DataFrame,
        generate_rules: bool = True,
    ) -> MiningResult:
        """Mine frequent itemsets using FP-Growth.
        
        Args:
            data: Binary transaction DataFrame (one-hot encoded)
            generate_rules: Whether to generate association rules
        
        Returns:
            MiningResult containing itemsets and rules
        """
        logger.info(f"Starting FP-Growth mining with min_support={self.min_support}")
        
        start_time = time.time()
        
        # Mine frequent itemsets
        frequent_itemsets = mlxtend_fpgrowth(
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
                    metric="confidence",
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
            algorithm="fp_growth",
            parameters={
                "min_support": self.min_support,
                "min_confidence": self.min_confidence,
                "min_lift": self.min_lift,
            }
        )
        
        logger.info(
            f"Found {len(frequent_itemsets)} frequent itemsets in {execution_time:.3f}s"
        )
        
        return self._result
    
    def fit_from_transactions(
        self,
        transactions: List[List[str]],
        generate_rules: bool = True,
    ) -> MiningResult:
        """Mine from raw transaction lists.
        
        Args:
            transactions: List of transaction lists
            generate_rules: Whether to generate rules
        
        Returns:
            MiningResult with itemsets and rules
        """
        # Encode transactions
        te = TransactionEncoder()
        te_array = te.fit(transactions).transform(transactions)
        df = pd.DataFrame(te_array, columns=te.columns_)
        
        return self.fit(df, generate_rules)
    
    def get_itemsets_by_length(self, length: int) -> pd.DataFrame:
        """Get itemsets of specific length.
        
        Args:
            length: Desired itemset length
        
        Returns:
            DataFrame with matching itemsets
        """
        if self._result is None:
            raise ValueError("No results. Run fit() first.")
        
        itemsets = self._result.frequent_itemsets
        mask = itemsets["itemsets"].apply(len) == length
        return itemsets[mask]
    
    def compare_with_apriori(
        self,
        data: pd.DataFrame,
    ) -> Dict[str, Any]:
        """Compare FP-Growth with Apriori performance.
        
        Args:
            data: Transaction DataFrame
        
        Returns:
            Dictionary with comparison metrics
        """
        from finance_intelligence.mining.apriori import AprioriMiner
        
        # Run FP-Growth
        fpg_result = self.fit(data, generate_rules=False)
        
        # Run Apriori
        apriori = AprioriMiner(
            min_support=self.min_support,
            min_confidence=self.min_confidence,
        )
        apr_result = apriori.fit(data, generate_rules=False)
        
        return {
            "fp_growth": {
                "itemsets_found": len(fpg_result.frequent_itemsets),
                "execution_time": fpg_result.execution_time,
            },
            "apriori": {
                "itemsets_found": len(apr_result.frequent_itemsets),
                "execution_time": apr_result.execution_time,
            },
            "speedup": (
                apr_result.execution_time / fpg_result.execution_time
                if fpg_result.execution_time > 0 else float("inf")
            ),
        }
