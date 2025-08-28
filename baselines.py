"""
Baseline Models for Make Data Count ML Project

This module implements comprehensive baseline models for statistical comparison
and performance benchmarking following PhD-level research standards.

Author: ML Enhancement Team
Date: 2024
"""

import logging
from typing import Dict, List, Optional, Tuple, Any, Union
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, classification_report
from scipy.sparse import csr_matrix
import re

from config import get_config
from utils import timer, safe_execute

# Configure logging
logger = logging.getLogger(__name__)


class NaiveFrequencyBaseline(BaseEstimator, ClassifierMixin):
    """
    Naive baseline that always predicts the most frequent class.
    
    This serves as the absolute minimum performance threshold.
    Any ML model should significantly outperform this baseline.
    """
    
    def __init__(self):
        self.most_frequent_class_ = None
        self.classes_ = None
        self.class_counts_ = None
        
    def fit(self, X, y):
        """Fit by finding the most frequent class."""
        self.classes_, counts = np.unique(y, return_counts=True)
        self.class_counts_ = dict(zip(self.classes_, counts))
        self.most_frequent_class_ = self.classes_[np.argmax(counts)]
        
        logger.info(f"Naive baseline: Most frequent class is '{self.most_frequent_class_}' "
                   f"({max(counts)}/{len(y)} = {max(counts)/len(y):.3f})")
        
        return self
    
    def predict(self, X):
        """Predict most frequent class for all samples."""
        if self.most_frequent_class_ is None:
            raise ValueError("Model must be fitted before prediction")
        
        n_samples = X.shape[0] if hasattr(X, 'shape') else len(X)
        return np.full(n_samples, self.most_frequent_class_)
    
    def predict_proba(self, X):
        """Return dummy probabilities."""
        if self.classes_ is None:
            raise ValueError("Model must be fitted before prediction")
        
        n_samples = X.shape[0] if hasattr(X, 'shape') else len(X)
        n_classes = len(self.classes_)
        
        probas = np.zeros((n_samples, n_classes))
        most_frequent_idx = np.where(self.classes_ == self.most_frequent_class_)[0][0]
        probas[:, most_frequent_idx] = 1.0
        
        return probas


class RandomStratifiedBaseline(BaseEstimator, ClassifierMixin):
    """
    Random baseline that respects class priors from training data.
    
    This baseline provides a more sophisticated random prediction
    that maintains the original class distribution.
    """
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.classes_ = None
        self.class_priors_ = None
        self.rng_ = None
        
    def fit(self, X, y):
        """Fit by learning class priors."""
        self.rng_ = np.random.RandomState(self.random_state)
        self.classes_, counts = np.unique(y, return_counts=True)
        self.class_priors_ = counts / len(y)
        
        logger.info(f"Random stratified baseline: Class priors = {dict(zip(self.classes_, self.class_priors_))}")
        
        return self
    
    def predict(self, X):
        """Predict using class priors."""
        if self.classes_ is None:
            raise ValueError("Model must be fitted before prediction")
        
        n_samples = X.shape[0] if hasattr(X, 'shape') else len(X)
        return self.rng_.choice(self.classes_, size=n_samples, p=self.class_priors_)
    
    def predict_proba(self, X):
        """Return probabilities based on class priors."""
        if self.classes_ is None:
            raise ValueError("Model must be fitted before prediction")
        
        n_samples = X.shape[0] if hasattr(X, 'shape') else len(X)
        probas = np.tile(self.class_priors_, (n_samples, 1))
        
        return probas


class HeuristicRuleBaseline(BaseEstimator, ClassifierMixin):
    """
    Heuristic baseline using simple rules for dataset citation classification.
    
    Rules based on domain knowledge:
    1. If DOI present → Primary (likely original dataset)
    2. If URL present → Secondary (likely external reference)  
    3. If specific keywords → Primary/Secondary
    4. Otherwise → Missing
    """
    
    def __init__(self):
        self.classes_ = None
        self.rules_ = {
            'doi_patterns': [
                r'doi:\s*10\.\d+',
                r'https?://doi\.org/',
                r'https?://dx\.doi\.org/',
                r'10\.\d+/\S+'
            ],
            'url_patterns': [
                r'https?://[^\s]+',
                r'www\.[^\s]+',
                r'ftp://[^\s]+'
            ],
            'primary_keywords': [
                'dataset', 'data', 'database', 'repository',
                'collection', 'archive', 'resource', 'corpus'
            ],
            'secondary_keywords': [
                'available', 'obtained', 'downloaded', 'accessed',
                'retrieved', 'source', 'reference', 'cited'
            ]
        }
        
    def fit(self, X, y):
        """Fit by learning class labels (no actual training needed)."""
        self.classes_ = np.unique(y)
        logger.info(f"Heuristic baseline: Learned {len(self.classes_)} classes: {self.classes_}")
        return self
    
    def predict(self, X):
        """Predict using heuristic rules."""
        if self.classes_ is None:
            raise ValueError("Model must be fitted before prediction")
        
        predictions = []
        
        for text in X:
            if not isinstance(text, str):
                text = str(text) if text is not None else ""
            
            text_lower = text.lower()
            prediction = self._apply_rules(text_lower)
            predictions.append(prediction)
        
        return np.array(predictions)
    
    def _apply_rules(self, text: str) -> str:
        """Apply heuristic rules to classify text."""
        # Rule 1: Check for DOI patterns (strong indicator of Primary)
        for pattern in self.rules_['doi_patterns']:
            if re.search(pattern, text, re.IGNORECASE):
                return 'Primary'
        
        # Rule 2: Check for URL patterns (indicator of Secondary)
        url_count = 0
        for pattern in self.rules_['url_patterns']:
            if re.search(pattern, text, re.IGNORECASE):
                url_count += 1
        
        # Rule 3: Check for primary keywords
        primary_score = sum(1 for keyword in self.rules_['primary_keywords'] 
                           if keyword in text)
        
        # Rule 4: Check for secondary keywords
        secondary_score = sum(1 for keyword in self.rules_['secondary_keywords'] 
                             if keyword in text)
        
        # Decision logic
        if primary_score >= 2:  # Strong primary indicators
            return 'Primary'
        elif secondary_score >= 2 or url_count >= 2:  # Strong secondary indicators
            return 'Secondary'
        elif primary_score > secondary_score:
            return 'Primary'
        elif secondary_score > primary_score:
            return 'Secondary'
        elif url_count > 0:  # Weak secondary indicator
            return 'Secondary'
        else:
            return 'Missing'  # No clear indicators
    
    def predict_proba(self, X):
        """Return confidence-based probabilities."""
        if self.classes_ is None:
            raise ValueError("Model must be fitted before prediction")
        
        predictions = self.predict(X)
        n_samples = len(predictions)
        n_classes = len(self.classes_)
        
        probas = np.zeros((n_samples, n_classes))
        
        for i, pred in enumerate(predictions):
            class_idx = np.where(self.classes_ == pred)[0][0]
            # Assign high confidence to predicted class, low to others
            probas[i, class_idx] = 0.8
            probas[i, :] += 0.2 / n_classes  # Small probability to all classes
            probas[i, class_idx] += 0.2 - (0.2 / n_classes)  # Adjust predicted class
        
        return probas


class SimpleLinearBaseline(BaseEstimator, ClassifierMixin):
    """
    Simple linear baseline using basic TF-IDF features and logistic regression.
    
    This represents a reasonable classical ML approach without sophisticated
    feature engineering or model complexity.
    """
    
    def __init__(self, max_features: int = 1000, random_state: int = 42):
        self.max_features = max_features
        self.random_state = random_state
        self.pipeline_ = None
        self.classes_ = None
        
    def fit(self, X, y):
        """Fit simple TF-IDF + Logistic Regression pipeline."""
        self.classes_ = np.unique(y)
        
        # Create simple pipeline
        self.pipeline_ = Pipeline([
            ('tfidf', TfidfVectorizer(
                max_features=self.max_features,
                ngram_range=(1, 2),
                lowercase=True,
                stop_words='english',
                min_df=2,
                max_df=0.95
            )),
            ('classifier', LogisticRegression(
                random_state=self.random_state,
                max_iter=1000,
                class_weight='balanced'
            ))
        ])
        
        # Convert sparse matrix to text if needed
        if hasattr(X, 'toarray'):
            # If X is a sparse matrix, we need text data
            logger.warning("SimpleLinearBaseline expects text data, got sparse matrix")
            X_text = [f"text_{i}" for i in range(X.shape[0])]  # Dummy text
        else:
            X_text = X
        
        self.pipeline_.fit(X_text, y)
        
        logger.info(f"Simple linear baseline: Fitted with {self.max_features} max features")
        
        return self
    
    def predict(self, X):
        """Predict using the fitted pipeline."""
        if self.pipeline_ is None:
            raise ValueError("Model must be fitted before prediction")
        
        # Convert sparse matrix to text if needed
        if hasattr(X, 'toarray'):
            X_text = [f"text_{i}" for i in range(X.shape[0])]  # Dummy text
        else:
            X_text = X
        
        return self.pipeline_.predict(X_text)
    
    def predict_proba(self, X):
        """Return prediction probabilities."""
        if self.pipeline_ is None:
            raise ValueError("Model must be fitted before prediction")
        
        # Convert sparse matrix to text if needed
        if hasattr(X, 'toarray'):
            X_text = [f"text_{i}" for i in range(X.shape[0])]  # Dummy text
        else:
            X_text = X
        
        return self.pipeline_.predict_proba(X_text)


class BaselineEvaluator:
    """
    Comprehensive baseline evaluation framework.
    
    Evaluates all baseline models and provides statistical comparisons
    for establishing performance thresholds.
    """
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.baselines_ = {}
        self.results_ = {}
        
    def initialize_baselines(self) -> Dict[str, BaseEstimator]:
        """Initialize all baseline models."""
        self.baselines_ = {
            'naive_frequent': NaiveFrequencyBaseline(),
            'random_stratified': RandomStratifiedBaseline(random_state=self.random_state),
            'heuristic_rules': HeuristicRuleBaseline(),
            'simple_linear': SimpleLinearBaseline(random_state=self.random_state),
            'sklearn_dummy_frequent': DummyClassifier(strategy='most_frequent', random_state=self.random_state),
            'sklearn_dummy_stratified': DummyClassifier(strategy='stratified', random_state=self.random_state),
            'sklearn_dummy_uniform': DummyClassifier(strategy='uniform', random_state=self.random_state)
        }
        
        logger.info(f"Initialized {len(self.baselines_)} baseline models")
        return self.baselines_
    
    @timer
    def evaluate_all_baselines(self, X_train, y_train, X_test, y_test, 
                              X_text_train=None, X_text_test=None) -> Dict[str, Dict[str, float]]:
        """
        Evaluate all baseline models comprehensively.
        
        Args:
            X_train: Training features (sparse matrix or text)
            y_train: Training labels
            X_test: Test features (sparse matrix or text)
            y_test: Test labels
            X_text_train: Text data for training (if X_train is sparse)
            X_text_test: Text data for testing (if X_test is sparse)
            
        Returns:
            Dictionary of results for each baseline
        """
        if not self.baselines_:
            self.initialize_baselines()
        
        self.results_ = {}
        
        for name, baseline in self.baselines_.items():
            logger.info(f"Evaluating baseline: {name}")
            
            try:
                # Determine input data type
                if name in ['heuristic_rules', 'simple_linear'] and X_text_train is not None:
                    # These baselines need text data
                    train_X = X_text_train
                    test_X = X_text_test
                else:
                    # Other baselines can work with any input
                    train_X = X_train
                    test_X = X_test
                
                # Fit and predict
                baseline.fit(train_X, y_train)
                y_pred = baseline.predict(test_X)
                
                # Get probabilities if available
                try:
                    y_proba = baseline.predict_proba(test_X)
                except:
                    y_proba = None
                
                # Calculate metrics
                results = self._calculate_baseline_metrics(y_test, y_pred, y_proba)
                results['model_name'] = name
                
                self.results_[name] = results
                
                logger.info(f"{name}: F1={results['f1_weighted']:.4f}, "
                           f"Accuracy={results['accuracy']:.4f}")
                
            except Exception as e:
                logger.error(f"Error evaluating baseline {name}: {str(e)}")
                self.results_[name] = {
                    'error': str(e),
                    'f1_weighted': 0.0,
                    'accuracy': 0.0
                }
        
        return self.results_
    
    def _calculate_baseline_metrics(self, y_true, y_pred, y_proba=None) -> Dict[str, float]:
        """Calculate comprehensive metrics for baseline evaluation."""
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            classification_report, log_loss
        )
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted'),
            'f1_macro': f1_score(y_true, y_pred, average='macro'),
            'f1_micro': f1_score(y_true, y_pred, average='micro'),
            'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0)
        }
        
        # Add log loss if probabilities available
        if y_proba is not None:
            try:
                metrics['log_loss'] = log_loss(y_true, y_proba)
            except:
                metrics['log_loss'] = np.inf
        
        return metrics
    
    def get_best_baseline(self, metric: str = 'f1_weighted') -> Tuple[str, Dict[str, float]]:
        """Get the best performing baseline model."""
        if not self.results_:
            raise ValueError("No baseline results available. Run evaluate_all_baselines first.")
        
        valid_results = {name: results for name, results in self.results_.items() 
                        if 'error' not in results}
        
        if not valid_results:
            raise ValueError("No valid baseline results available")
        
        best_name = max(valid_results.keys(), key=lambda k: valid_results[k].get(metric, 0))
        best_results = valid_results[best_name]
        
        logger.info(f"Best baseline: {best_name} with {metric}={best_results[metric]:.4f}")
        
        return best_name, best_results
    
    def generate_baseline_report(self) -> str:
        """Generate comprehensive baseline evaluation report."""
        if not self.results_:
            return "No baseline results available."
        
        report = "# Baseline Model Evaluation Report\n\n"
        report += f"Evaluated {len(self.results_)} baseline models:\n\n"
        
        # Sort by F1 score
        sorted_results = sorted(
            [(name, results) for name, results in self.results_.items() 
             if 'error' not in results],
            key=lambda x: x[1].get('f1_weighted', 0),
            reverse=True
        )
        
        report += "| Model | F1 (Weighted) | Accuracy | Precision | Recall |\n"
        report += "|-------|---------------|----------|-----------|--------|\n"
        
        for name, results in sorted_results:
            report += f"| {name} | {results['f1_weighted']:.4f} | "
            report += f"{results['accuracy']:.4f} | "
            report += f"{results['precision_weighted']:.4f} | "
            report += f"{results['recall_weighted']:.4f} |\n"
        
        # Add error cases
        error_cases = [(name, results) for name, results in self.results_.items() 
                      if 'error' in results]
        
        if error_cases:
            report += "\n## Failed Baselines:\n"
            for name, results in error_cases:
                report += f"- **{name}**: {results['error']}\n"
        
        return report


def create_baseline_suite() -> BaselineEvaluator:
    """Create a complete baseline evaluation suite."""
    evaluator = BaselineEvaluator()
    evaluator.initialize_baselines()
    return evaluator


# Convenience functions for quick baseline evaluation
def evaluate_naive_baseline(y_train, y_test) -> Dict[str, float]:
    """Quick evaluation of naive frequency baseline."""
    baseline = NaiveFrequencyBaseline()
    baseline.fit(None, y_train)  # Doesn't need X
    y_pred = baseline.predict(np.zeros(len(y_test)))  # Dummy X
    
    return {
        'f1_weighted': f1_score(y_test, y_pred, average='weighted'),
        'accuracy': (y_pred == y_test).mean()
    }


def evaluate_random_baseline(y_train, y_test, random_state: int = 42) -> Dict[str, float]:
    """Quick evaluation of random stratified baseline."""
    baseline = RandomStratifiedBaseline(random_state=random_state)
    baseline.fit(None, y_train)  # Doesn't need X
    y_pred = baseline.predict(np.zeros(len(y_test)))  # Dummy X
    
    return {
        'f1_weighted': f1_score(y_test, y_pred, average='weighted'),
        'accuracy': (y_pred == y_test).mean()
    }


if __name__ == "__main__":
    # Example usage
    logger.info("Baseline models module loaded successfully")
    
    # Create sample data for testing
    np.random.seed(42)
    sample_texts = [f"Sample text {i} with content" for i in range(100)]
    sample_labels = np.random.choice(['Primary', 'Secondary', 'Missing'], 100, p=[0.7, 0.2, 0.1])
    
    # Test baseline evaluator
    evaluator = create_baseline_suite()
    print("Baseline suite created successfully")
    print(f"Available baselines: {list(evaluator.baselines_.keys())}")
