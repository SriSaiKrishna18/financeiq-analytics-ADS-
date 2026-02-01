"""Benchmarking utilities for Finance Intelligence."""

import functools
import time
from typing import Any, Callable, Optional
import logging


logger = logging.getLogger(__name__)


class Timer:
    """Context manager for timing code blocks.
    
    Example:
        >>> with Timer("My operation") as t:
        ...     # Do something
        >>> print(f"Took {t.elapsed:.3f}s")
    """
    
    def __init__(self, name: Optional[str] = None, verbose: bool = True) -> None:
        """Initialize Timer.
        
        Args:
            name: Name for the operation being timed
            verbose: Print timing information
        """
        self.name = name or "Operation"
        self.verbose = verbose
        self.start_time: float = 0
        self.end_time: float = 0
        self.elapsed: float = 0
    
    def __enter__(self) -> "Timer":
        """Start the timer."""
        self.start_time = time.perf_counter()
        return self
    
    def __exit__(self, *args: Any) -> None:
        """Stop the timer and report."""
        self.end_time = time.perf_counter()
        self.elapsed = self.end_time - self.start_time
        
        if self.verbose:
            logger.info(f"{self.name} completed in {self.elapsed:.3f}s")


def benchmark(func: Callable) -> Callable:
    """Decorator to benchmark function execution time.
    
    Example:
        >>> @benchmark
        ... def my_function():
        ...     # Do something
    """
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info(f"{func.__name__} executed in {elapsed:.3f}s")
        return result
    
    return wrapper
