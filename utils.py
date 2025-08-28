"""
Utility Functions for Make Data Count ML Project

This module provides common utility functions for logging, file operations,
data validation, and other helper functions used throughout the project.

Author: ML Enhancement Team
Date: 2024
"""

import os
import sys
import json
import pickle
import logging
import hashlib
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Union, Tuple, Callable
from functools import wraps
import time
import warnings

import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix, issparse


# Configure logging
logger = logging.getLogger(__name__)


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger:
    """
    Setup logging configuration for the project.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional log file path
        
    Returns:
        Configured logger instance
    """
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=handlers,
        force=True
    )
    
    return logging.getLogger(__name__)


def timer(func: Callable) -> Callable:
    """
    Decorator to measure function execution time.
    
    Args:
        func: Function to time
        
    Returns:
        Wrapped function with timing
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        logger.info(f"{func.__name__} executed in {end_time - start_time:.4f} seconds")
        return result
    return wrapper


def safe_execute(func: Callable, *args, default=None, **kwargs) -> Any:
    """
    Safely execute a function with error handling.
    
    Args:
        func: Function to execute
        *args: Function arguments
        default: Default value to return on error
        **kwargs: Function keyword arguments
        
    Returns:
        Function result or default value on error
    """
    try:
        return func(*args, **kwargs)
    except Exception as e:
        logger.warning(f"Error executing {func.__name__}: {str(e)}")
        return default


def ensure_dir(path: Union[str, Path]) -> Path:
    """
    Ensure directory exists, create if it doesn't.
    
    Args:
        path: Directory path
        
    Returns:
        Path object of the directory
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_file_hash(file_path: Union[str, Path], algorithm: str = "md5") -> str:
    """
    Calculate hash of a file.
    
    Args:
        file_path: Path to file
        algorithm: Hash algorithm (md5, sha1, sha256)
        
    Returns:
        Hexadecimal hash string
    """
    hash_func = hashlib.new(algorithm)
    
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_func.update(chunk)
    
    return hash_func.hexdigest()


def save_json(data: Any, file_path: Union[str, Path], indent: int = 2) -> None:
    """
    Save data to JSON file with error handling.
    
    Args:
        data: Data to save
        file_path: Output file path
        indent: JSON indentation
    """
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=indent, default=str, ensure_ascii=False)
        logger.info(f"Data saved to {file_path}")
    except Exception as e:
        logger.error(f"Error saving JSON to {file_path}: {str(e)}")
        raise


def load_json(file_path: Union[str, Path]) -> Any:
    """
    Load data from JSON file with error handling.
    
    Args:
        file_path: Input file path
        
    Returns:
        Loaded data
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        logger.info(f"Data loaded from {file_path}")
        return data
    except Exception as e:
        logger.error(f"Error loading JSON from {file_path}: {str(e)}")
        raise


def save_pickle(obj: Any, file_path: Union[str, Path]) -> None:
    """
    Save object to pickle file with error handling.
    
    Args:
        obj: Object to save
        file_path: Output file path
    """
    try:
        with open(file_path, 'wb') as f:
            pickle.dump(obj, f)
        logger.info(f"Object saved to {file_path}")
    except Exception as e:
        logger.error(f"Error saving pickle to {file_path}: {str(e)}")
        raise


def load_pickle(file_path: Union[str, Path]) -> Any:
    """
    Load object from pickle file with error handling.
    
    Args:
        file_path: Input file path
        
    Returns:
        Loaded object
    """
    try:
        with open(file_path, 'rb') as f:
            obj = pickle.load(f)
        logger.info(f"Object loaded from {file_path}")
        return obj
    except Exception as e:
        logger.error(f"Error loading pickle from {file_path}: {str(e)}")
        raise


def validate_dataframe(df: pd.DataFrame, required_columns: List[str] = None, 
                      min_rows: int = 1) -> Tuple[bool, List[str]]:
    """
    Validate DataFrame structure and content.
    
    Args:
        df: DataFrame to validate
        required_columns: List of required column names
        min_rows: Minimum number of rows required
        
    Returns:
        Tuple of (is_valid, list_of_issues)
    """
    issues = []
    
    if df is None:
        issues.append("DataFrame is None")
        return False, issues
    
    if df.empty:
        issues.append("DataFrame is empty")
    
    if len(df) < min_rows:
        issues.append(f"DataFrame has {len(df)} rows, minimum {min_rows} required")
    
    if required_columns:
        missing_cols = set(required_columns) - set(df.columns)
        if missing_cols:
            issues.append(f"Missing required columns: {missing_cols}")
    
    # Check for duplicate columns
    if len(df.columns) != len(set(df.columns)):
        issues.append("DataFrame has duplicate column names")
    
    return len(issues) == 0, issues


def validate_file_exists(file_path: Union[str, Path], file_type: str = "file") -> bool:
    """
    Validate that a file or directory exists.
    
    Args:
        file_path: Path to validate
        file_type: Type of path ("file" or "directory")
        
    Returns:
        True if path exists and is correct type
    """
    path = Path(file_path)
    
    if not path.exists():
        logger.warning(f"{file_type.capitalize()} does not exist: {file_path}")
        return False
    
    if file_type == "file" and not path.is_file():
        logger.warning(f"Path exists but is not a file: {file_path}")
        return False
    
    if file_type == "directory" and not path.is_dir():
        logger.warning(f"Path exists but is not a directory: {file_path}")
        return False
    
    return True


def get_memory_usage(obj: Any) -> str:
    """
    Get memory usage of an object in human-readable format.
    
    Args:
        obj: Object to measure
        
    Returns:
        Memory usage string
    """
    if isinstance(obj, pd.DataFrame):
        memory_bytes = obj.memory_usage(deep=True).sum()
    elif isinstance(obj, np.ndarray):
        memory_bytes = obj.nbytes
    elif issparse(obj):
        memory_bytes = obj.data.nbytes + obj.indices.nbytes + obj.indptr.nbytes
    else:
        memory_bytes = sys.getsizeof(obj)
    
    return format_bytes(memory_bytes)


def format_bytes(bytes_value: int) -> str:
    """
    Format bytes into human-readable string.
    
    Args:
        bytes_value: Number of bytes
        
    Returns:
        Formatted string (e.g., "1.5 MB")
    """
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes_value < 1024.0:
            return f"{bytes_value:.1f} {unit}"
        bytes_value /= 1024.0
    return f"{bytes_value:.1f} PB"


def chunk_list(lst: List[Any], chunk_size: int) -> List[List[Any]]:
    """
    Split list into chunks of specified size.
    
    Args:
        lst: List to chunk
        chunk_size: Size of each chunk
        
    Returns:
        List of chunks
    """
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]


def flatten_dict(d: Dict[str, Any], parent_key: str = '', sep: str = '.') -> Dict[str, Any]:
    """
    Flatten nested dictionary.
    
    Args:
        d: Dictionary to flatten
        parent_key: Parent key prefix
        sep: Separator for nested keys
        
    Returns:
        Flattened dictionary
    """
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def get_class_distribution(y: Union[List, np.ndarray, pd.Series]) -> Dict[Any, int]:
    """
    Get class distribution from labels.
    
    Args:
        y: Labels array
        
    Returns:
        Dictionary with class counts
    """
    if isinstance(y, pd.Series):
        return y.value_counts().to_dict()
    else:
        unique, counts = np.unique(y, return_counts=True)
        return dict(zip(unique, counts))


def print_class_distribution(y: Union[List, np.ndarray, pd.Series], title: str = "Class Distribution") -> None:
    """
    Print formatted class distribution.
    
    Args:
        y: Labels array
        title: Title for the distribution
    """
    dist = get_class_distribution(y)
    total = sum(dist.values())
    
    print(f"\n{title}:")
    print("-" * len(title))
    for class_label, count in sorted(dist.items()):
        percentage = (count / total) * 100
        print(f"{class_label}: {count:,} ({percentage:.1f}%)")
    print(f"Total: {total:,}")


def suppress_warnings(func: Callable) -> Callable:
    """
    Decorator to suppress warnings for a function.
    
    Args:
        func: Function to wrap
        
    Returns:
        Wrapped function with warnings suppressed
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return func(*args, **kwargs)
    return wrapper


def create_temp_file(suffix: str = '.tmp', prefix: str = 'mdc_', dir: Optional[str] = None) -> str:
    """
    Create a temporary file and return its path.
    
    Args:
        suffix: File suffix
        prefix: File prefix
        dir: Directory for temp file
        
    Returns:
        Path to temporary file
    """
    fd, path = tempfile.mkstemp(suffix=suffix, prefix=prefix, dir=dir)
    os.close(fd)  # Close file descriptor
    return path


def cleanup_temp_files(temp_files: List[str]) -> None:
    """
    Clean up temporary files.
    
    Args:
        temp_files: List of temporary file paths
    """
    for temp_file in temp_files:
        try:
            if os.path.exists(temp_file):
                os.remove(temp_file)
                logger.debug(f"Removed temporary file: {temp_file}")
        except Exception as e:
            logger.warning(f"Failed to remove temporary file {temp_file}: {str(e)}")


def get_system_info() -> Dict[str, Any]:
    """
    Get system information for debugging and logging.
    
    Returns:
        Dictionary with system information
    """
    import platform
    import psutil
    
    info = {
        'platform': platform.platform(),
        'python_version': platform.python_version(),
        'cpu_count': psutil.cpu_count(),
        'memory_total': format_bytes(psutil.virtual_memory().total),
        'memory_available': format_bytes(psutil.virtual_memory().available),
    }
    
    # Add GPU information if available
    try:
        import torch
        if torch.cuda.is_available():
            info['gpu_count'] = torch.cuda.device_count()
            info['gpu_name'] = torch.cuda.get_device_name(0)
            info['gpu_memory'] = format_bytes(torch.cuda.get_device_properties(0).total_memory)
    except ImportError:
        pass
    
    return info


def log_system_info() -> None:
    """Log system information."""
    info = get_system_info()
    logger.info("System Information:")
    for key, value in info.items():
        logger.info(f"  {key}: {value}")


class ProgressTracker:
    """Simple progress tracker for long-running operations."""
    
    def __init__(self, total: int, description: str = "Processing"):
        self.total = total
        self.current = 0
        self.description = description
        self.start_time = time.time()
    
    def update(self, increment: int = 1) -> None:
        """Update progress by increment."""
        self.current += increment
        self._print_progress()
    
    def _print_progress(self) -> None:
        """Print current progress."""
        if self.total > 0:
            percentage = (self.current / self.total) * 100
            elapsed = time.time() - self.start_time
            
            if self.current > 0:
                eta = (elapsed / self.current) * (self.total - self.current)
                eta_str = f"ETA: {eta:.1f}s"
            else:
                eta_str = "ETA: --"
            
            print(f"\r{self.description}: {self.current}/{self.total} ({percentage:.1f}%) - {eta_str}", end="")
            
            if self.current >= self.total:
                print(f"\n{self.description} completed in {elapsed:.1f}s")


# Initialize logger for this module
logger = setup_logging()
