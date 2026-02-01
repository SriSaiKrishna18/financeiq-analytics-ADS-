"""
Finance Intelligence - Personal Finance Analytics Platform

A production-grade analytics platform for personal finance data with
advanced visualization, association rule mining, and machine learning.
"""

__version__ = "1.0.0"
__author__ = "Sri Sai Krishna"

from finance_intelligence.config.settings import Settings
from finance_intelligence.data.loader import DataLoader
from finance_intelligence.data.preprocessor import Preprocessor

__all__ = [
    "Settings",
    "DataLoader", 
    "Preprocessor",
    "__version__",
]
