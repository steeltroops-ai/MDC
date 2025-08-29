"""
Configuration Management for Make Data Count ML Project

This module provides centralized configuration management for all project components
including file paths, model parameters, validation settings, and environment variables.

Author: ML Enhancement Team
Date: 2024
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Union, Any
from dataclasses import dataclass, field
import logging


@dataclass
class DataConfig:
    """Data-related configuration settings."""
    
    # Base paths
    project_root: Path = field(default_factory=lambda: Path.cwd())
    input_root: Optional[Path] = None
    output_root: Optional[Path] = None
    
    # Data directories
    train_dir: Optional[Path] = None
    test_dir: Optional[Path] = None
    train_xml_dir: Optional[Path] = None
    train_pdf_dir: Optional[Path] = None
    test_xml_dir: Optional[Path] = None
    test_pdf_dir: Optional[Path] = None
    
    # Data files
    train_labels_file: str = "train_labels.csv"
    sample_submission_file: str = "sample_submission.csv"
    submission_file: str = "submission.csv"
    
    # Data processing
    max_text_length: int = 10000
    min_text_length: int = 50
    text_encoding: str = "utf-8"
    
    def __post_init__(self):
        """Initialize derived paths after object creation."""
        self._setup_paths()
    
    def _setup_paths(self):
        """Setup all derived paths based on project root."""
        if self.input_root is None:
            # Try to detect environment (Kaggle, local, etc.)
            kaggle_input = Path("/kaggle/input")
            if kaggle_input.exists():
                self.input_root = kaggle_input
            else:
                self.input_root = self.project_root
        
        if self.output_root is None:
            kaggle_working = Path("/kaggle/working")
            if kaggle_working.exists():
                self.output_root = kaggle_working
            else:
                self.output_root = self.project_root
        
        # Setup data directories
        self.train_dir = self.input_root / "train"
        self.test_dir = self.input_root / "test"
        self.train_xml_dir = self.train_dir / "XML"
        self.train_pdf_dir = self.train_dir / "PDF"
        self.test_xml_dir = self.test_dir / "XML"
        self.test_pdf_dir = self.test_dir / "PDF"


@dataclass
class ModelConfig:
    """Model-related configuration settings."""
    
    # SciBERT configuration
    scibert_model_name: str = "allenai/scibert_scivocab_uncased"
    max_sequence_length: int = 512
    batch_size: int = 16
    learning_rate: float = 2e-5
    num_epochs: int = 3
    warmup_steps: int = 500
    weight_decay: float = 0.01
    dropout_rate: float = 0.3
    
    # Multi-task configuration
    num_classification_labels: int = 2
    num_span_labels: int = 3
    num_section_labels: int = 8
    task_weights: Dict[str, float] = field(default_factory=lambda: {
        'span_detection': 1.0,
        'classification': 1.0,
        'confidence': 0.5,
        'section': 0.5
    })
    
    # Classical ML configuration
    random_forest_params: Dict[str, Any] = field(default_factory=lambda: {
        'n_estimators': 100,
        'max_depth': None,
        'min_samples_split': 2,
        'min_samples_leaf': 1,
        'random_state': 42
    })
    
    xgboost_params: Dict[str, Any] = field(default_factory=lambda: {
        'n_estimators': 100,
        'max_depth': 6,
        'learning_rate': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': 42
    })
    
    logistic_regression_params: Dict[str, Any] = field(default_factory=lambda: {
        'C': 1.0,
        'max_iter': 1000,
        'random_state': 42
    })
    
    # Feature engineering
    tfidf_word_params: Dict[str, Any] = field(default_factory=lambda: {
        'max_features': 3000,
        'ngram_range': (1, 2),
        'lowercase': True,
        'strip_accents': 'unicode',
        'min_df': 1,
        'max_df': 0.98,
        'stop_words': None,
        'token_pattern': r'\b\w+\b'
    })
    
    tfidf_char_params: Dict[str, Any] = field(default_factory=lambda: {
        'max_features': 1500,
        'analyzer': 'char',
        'ngram_range': (2, 4),
        'lowercase': True,
        'min_df': 1
    })


@dataclass
class ValidationConfig:
    """Validation and evaluation configuration settings."""
    
    # Cross-validation settings
    cv_folds: int = 5
    cv_random_state: int = 42
    cv_shuffle: bool = True
    
    # Validation strategies
    validation_strategies: List[str] = field(default_factory=lambda: [
        'group_kfold', 'stratified', 'temporal', 'adversarial'
    ])
    
    # Statistical testing
    confidence_level: float = 0.95
    significance_level: float = 0.05
    bootstrap_samples: int = 1000
    
    # Performance thresholds
    min_f1_score: float = 0.5
    min_precision: float = 0.5
    min_recall: float = 0.5
    
    # Overfitting detection
    overfitting_threshold: float = 0.1
    early_stopping_patience: int = 5
    early_stopping_min_delta: float = 0.001


@dataclass
class ProcessingConfig:
    """Data processing configuration settings."""
    
    # Text extraction
    pdf_extraction_methods: List[str] = field(default_factory=lambda: [
        'pdfminer', 'pypdf2', 'pymupdf', 'text_fallback'
    ])
    quality_threshold: int = 100
    max_extraction_attempts: int = 3
    
    # Preprocessing
    remove_special_chars: bool = True
    normalize_whitespace: bool = True
    convert_to_lowercase: bool = False  # Preserve case for scientific text
    remove_urls: bool = False  # Keep URLs as they're important features
    remove_emails: bool = False
    
    # Feature processing
    use_sparse_matrices: bool = True
    feature_selection_threshold: float = 0.01
    max_features_per_method: int = 5000


@dataclass
class LoggingConfig:
    """Logging configuration settings."""
    
    log_level: str = "INFO"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_file: Optional[str] = "mdc_ml.log"
    console_logging: bool = True
    file_logging: bool = True
    
    def setup_logging(self):
        """Setup logging configuration."""
        logging.basicConfig(
            level=getattr(logging, self.log_level.upper()),
            format=self.log_format,
            handlers=self._get_handlers()
        )
    
    def _get_handlers(self) -> List[logging.Handler]:
        """Get logging handlers based on configuration."""
        handlers = []
        
        if self.console_logging:
            handlers.append(logging.StreamHandler())
        
        if self.file_logging and self.log_file:
            handlers.append(logging.FileHandler(self.log_file))
        
        return handlers


@dataclass
class EnvironmentConfig:
    """Environment-specific configuration settings."""
    
    # Random seeds for reproducibility
    random_seed: int = 42
    numpy_seed: int = 42
    torch_seed: int = 42
    
    # Hardware configuration
    use_gpu: bool = True
    gpu_memory_fraction: float = 0.8
    num_workers: int = 4
    
    # Environment detection
    is_kaggle: bool = field(default_factory=lambda: Path("/kaggle").exists())
    is_colab: bool = field(default_factory=lambda: 'COLAB_GPU' in os.environ)
    is_local: bool = field(default_factory=lambda: not (
        Path("/kaggle").exists() or 'COLAB_GPU' in os.environ
    ))
    
    def setup_seeds(self):
        """Setup all random seeds for reproducibility."""
        import random
        import numpy as np
        
        random.seed(self.random_seed)
        np.random.seed(self.numpy_seed)
        
        try:
            import torch
            torch.manual_seed(self.torch_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.torch_seed)
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
        except ImportError:
            pass


class Config:
    """Main configuration class that combines all configuration components."""
    
    def __init__(self, config_file: Optional[str] = None):
        """Initialize configuration from file or defaults."""
        self.data = DataConfig()
        self.model = ModelConfig()
        self.validation = ValidationConfig()
        self.processing = ProcessingConfig()
        self.logging = LoggingConfig()
        self.environment = EnvironmentConfig()
        
        if config_file:
            self.load_from_file(config_file)
        
        # Setup environment
        self.environment.setup_seeds()
        self.logging.setup_logging()
    
    def load_from_file(self, config_file: str):
        """Load configuration from JSON or YAML file."""
        import json
        
        config_path = Path(config_file)
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_file}")
        
        with open(config_path, 'r') as f:
            if config_path.suffix.lower() == '.json':
                config_data = json.load(f)
            else:
                # Try YAML if available
                try:
                    import yaml
                    config_data = yaml.safe_load(f)
                except ImportError:
                    raise ImportError("PyYAML required for YAML configuration files")
        
        self._update_from_dict(config_data)
    
    def _update_from_dict(self, config_data: Dict[str, Any]):
        """Update configuration from dictionary."""
        for section_name, section_data in config_data.items():
            if hasattr(self, section_name):
                section = getattr(self, section_name)
                for key, value in section_data.items():
                    if hasattr(section, key):
                        setattr(section, key, value)
    
    def save_to_file(self, config_file: str):
        """Save current configuration to file."""
        import json
        
        config_data = {
            'data': self.data.__dict__,
            'model': self.model.__dict__,
            'validation': self.validation.__dict__,
            'processing': self.processing.__dict__,
            'logging': self.logging.__dict__,
            'environment': self.environment.__dict__
        }
        
        # Convert Path objects to strings for JSON serialization
        config_data = self._convert_paths_to_strings(config_data)
        
        with open(config_file, 'w') as f:
            json.dump(config_data, f, indent=2, default=str)
    
    def _convert_paths_to_strings(self, data: Any) -> Any:
        """Convert Path objects to strings for serialization."""
        if isinstance(data, Path):
            return str(data)
        elif isinstance(data, dict):
            return {k: self._convert_paths_to_strings(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [self._convert_paths_to_strings(item) for item in data]
        else:
            return data
    
    def validate(self) -> List[str]:
        """Validate configuration and return list of issues."""
        issues = []
        
        # Validate data paths
        if not self.data.input_root.exists():
            issues.append(f"Input root directory does not exist: {self.data.input_root}")
        
        # Validate model parameters
        if self.model.batch_size <= 0:
            issues.append("Batch size must be positive")
        
        if self.model.learning_rate <= 0:
            issues.append("Learning rate must be positive")
        
        # Validate validation parameters
        if self.validation.cv_folds < 2:
            issues.append("Cross-validation folds must be at least 2")
        
        return issues


# Global configuration instance
config = Config()


def get_config() -> Config:
    """Get the global configuration instance."""
    return config


def update_config(**kwargs):
    """Update global configuration with keyword arguments."""
    global config
    for key, value in kwargs.items():
        if hasattr(config, key):
            setattr(config, key, value)
        else:
            # Try to find the attribute in sub-configurations
            for section_name in ['data', 'model', 'validation', 'processing', 'logging', 'environment']:
                section = getattr(config, section_name)
                if hasattr(section, key):
                    setattr(section, key, value)
                    break
