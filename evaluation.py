"""
Evaluation and Validation Module for Make Data Count ML Project

This module provides comprehensive evaluation frameworks, metrics calculation,
statistical testing, and performance analysis functionality.

Author: ML Enhancement Team
Date: 2024
"""

import logging
from typing import Dict, List, Optional, Tuple, Any, Union, Callable
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import csr_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Scikit-learn evaluation tools
from sklearn.model_selection import (
    StratifiedGroupKFold, StratifiedKFold, cross_val_score, 
    validation_curve, learning_curve
)
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score, 
    precision_score, recall_score, accuracy_score,
    roc_auc_score, average_precision_score, log_loss,
    make_scorer
)
from sklearn.base import BaseEstimator
from sklearn.calibration import calibration_curve

# Statistical testing
try:
    from scipy.stats import ttest_rel, wilcoxon
    from statsmodels.stats.contingency_tables import mcnemar
    STATS_AVAILABLE = True
except ImportError:
    STATS_AVAILABLE = False
    warnings.warn("Statistical testing libraries not fully available")

from config import get_config
from utils import timer, safe_execute, ProgressTracker

# Configure logging
logger = logging.getLogger(__name__)


class AdvancedValidationFramework:
    """Production-grade validation framework with multiple validation strategies."""
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.config = get_config()
        
        self.validation_strategies = {
            'group_kfold': self._group_kfold_validation,
            'stratified': self._stratified_validation,
            'temporal': self._temporal_validation,
            'adversarial': self._adversarial_validation
        }
        
        self.overfitting_detectors = {
            'validation_curve': self._detect_overfitting_curve,
            'early_stopping': self._early_stopping_monitor,
            'performance_gap': self._performance_gap_detector
        }
    
    @timer
    def comprehensive_validation(self, model: BaseEstimator, X: Union[np.ndarray, csr_matrix], 
                                y: np.ndarray, groups: Optional[np.ndarray] = None, 
                                timestamps: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Execute comprehensive validation with multiple strategies.
        
        Args:
            model: Model to validate
            X: Feature matrix
            y: Target labels
            groups: Group labels for grouped validation
            timestamps: Timestamps for temporal validation
            
        Returns:
            Comprehensive validation results
        """
        validation_results = {
            'strategies': {},
            'overfitting_analysis': {},
            'overall_score': 0.0,
            'confidence_interval': (0.0, 0.0),
            'recommendations': [],
            'validation_passed': False
        }
        
        try:
            # 1. Group K-Fold Validation (by article)
            if groups is not None:
                group_results = self._group_kfold_validation(model, X, y, groups)
                validation_results['strategies']['group_kfold'] = group_results
                logger.info(f"Group K-Fold CV: {group_results['mean_score']:.4f} ± {group_results['std_score']:.4f}")
            
            # 2. Stratified K-Fold Validation
            stratified_results = self._stratified_validation(model, X, y)
            validation_results['strategies']['stratified'] = stratified_results
            logger.info(f"Stratified CV: {stratified_results['mean_score']:.4f} ± {stratified_results['std_score']:.4f}")
            
            # 3. Temporal Validation (if timestamps available)
            if timestamps is not None:
                temporal_results = self._temporal_validation(model, X, y, timestamps)
                validation_results['strategies']['temporal'] = temporal_results
                logger.info(f"Temporal CV: {temporal_results['mean_score']:.4f} ± {temporal_results['std_score']:.4f}")
            
            # 4. Adversarial Validation
            adversarial_results = self._adversarial_validation(model, X, y)
            validation_results['strategies']['adversarial'] = adversarial_results
            
            # Calculate overall score (weighted average)
            scores = [result['mean_score'] for result in validation_results['strategies'].values()]
            validation_results['overall_score'] = np.mean(scores)
            validation_results['confidence_interval'] = self._calculate_confidence_interval(scores)
            
            # Check if validation passed
            validation_results['validation_passed'] = (
                validation_results['overall_score'] >= self.config.validation.min_f1_score
            )
            
            # Generate recommendations
            validation_results['recommendations'] = self._generate_recommendations(validation_results)
            
        except Exception as e:
            logger.error(f"Validation error: {str(e)}")
            validation_results['error'] = str(e)
        
        return validation_results
    
    def _group_kfold_validation(self, model: BaseEstimator, X, y, groups) -> Dict[str, Any]:
        """Perform grouped k-fold cross-validation."""
        cv = StratifiedGroupKFold(
            n_splits=self.config.validation.cv_folds,
            shuffle=self.config.validation.cv_shuffle,
            random_state=self.random_state
        )
        
        scorer = make_scorer(f1_score, average='weighted')
        scores = cross_val_score(model, X, y, groups=groups, cv=cv, scoring=scorer, n_jobs=-1)
        
        return {
            'mean_score': scores.mean(),
            'std_score': scores.std(),
            'scores': scores.tolist(),
            'cv_type': 'StratifiedGroupKFold',
            'n_splits': self.config.validation.cv_folds
        }
    
    def _stratified_validation(self, model: BaseEstimator, X, y) -> Dict[str, Any]:
        """Perform stratified k-fold cross-validation."""
        cv = StratifiedKFold(
            n_splits=self.config.validation.cv_folds,
            shuffle=self.config.validation.cv_shuffle,
            random_state=self.random_state
        )
        
        scorer = make_scorer(f1_score, average='weighted')
        scores = cross_val_score(model, X, y, cv=cv, scoring=scorer, n_jobs=-1)
        
        return {
            'mean_score': scores.mean(),
            'std_score': scores.std(),
            'scores': scores.tolist(),
            'cv_type': 'StratifiedKFold',
            'n_splits': self.config.validation.cv_folds
        }
    
    def _temporal_validation(self, model: BaseEstimator, X, y, timestamps) -> Dict[str, Any]:
        """Perform temporal validation (time-based splits)."""
        # Sort by timestamp and create time-based splits
        sorted_indices = np.argsort(timestamps)
        n_samples = len(sorted_indices)
        n_splits = self.config.validation.cv_folds
        
        scores = []
        split_size = n_samples // (n_splits + 1)
        
        for i in range(n_splits):
            # Use earlier data for training, later for testing
            train_end = (i + 1) * split_size
            test_start = train_end
            test_end = test_start + split_size
            
            if test_end > n_samples:
                break
            
            train_idx = sorted_indices[:train_end]
            test_idx = sorted_indices[test_start:test_end]
            
            model.fit(X[train_idx], y[train_idx])
            y_pred = model.predict(X[test_idx])
            score = f1_score(y[test_idx], y_pred, average='weighted')
            scores.append(score)
        
        scores = np.array(scores)
        return {
            'mean_score': scores.mean(),
            'std_score': scores.std(),
            'scores': scores.tolist(),
            'cv_type': 'Temporal',
            'n_splits': len(scores)
        }
    
    def _adversarial_validation(self, model: BaseEstimator, X, y) -> Dict[str, Any]:
        """Perform adversarial validation to detect distribution shift."""
        # Create binary classification problem: train vs test
        # This is a simplified version - in practice, you'd use actual test data
        n_samples = len(y)
        n_train = int(0.8 * n_samples)
        
        # Create adversarial labels
        adv_labels = np.concatenate([np.zeros(n_train), np.ones(n_samples - n_train)])
        
        # Shuffle data
        indices = np.random.RandomState(self.random_state).permutation(n_samples)
        X_adv = X[indices]
        y_adv = adv_labels[indices]
        
        # Train adversarial classifier
        from sklearn.ensemble import RandomForestClassifier
        adv_model = RandomForestClassifier(n_estimators=100, random_state=self.random_state)
        
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        adv_scores = cross_val_score(adv_model, X_adv, y_adv, cv=cv, scoring='roc_auc')
        
        # AUC close to 0.5 indicates no distribution shift
        distribution_shift = abs(adv_scores.mean() - 0.5)
        
        return {
            'mean_score': adv_scores.mean(),
            'std_score': adv_scores.std(),
            'distribution_shift': distribution_shift,
            'shift_detected': distribution_shift > 0.1,
            'cv_type': 'Adversarial'
        }
    
    def _calculate_confidence_interval(self, scores: List[float], confidence: float = 0.95) -> Tuple[float, float]:
        """Calculate confidence interval for scores."""
        if not scores:
            return (0.0, 0.0)
        
        scores_array = np.array(scores)
        mean_score = scores_array.mean()
        std_error = scores_array.std() / np.sqrt(len(scores_array))
        
        # Use t-distribution for small samples
        if len(scores_array) < 30:
            from scipy.stats import t
            t_value = t.ppf((1 + confidence) / 2, len(scores_array) - 1)
        else:
            from scipy.stats import norm
            t_value = norm.ppf((1 + confidence) / 2)
        
        margin_error = t_value * std_error
        return (mean_score - margin_error, mean_score + margin_error)
    
    def _generate_recommendations(self, validation_results: Dict[str, Any]) -> List[str]:
        """Generate recommendations based on validation results."""
        recommendations = []
        
        overall_score = validation_results['overall_score']
        
        if overall_score < self.config.validation.min_f1_score:
            recommendations.append(f"Overall F1 score ({overall_score:.3f}) below minimum threshold ({self.config.validation.min_f1_score})")
        
        # Check for overfitting
        strategies = validation_results['strategies']
        if 'group_kfold' in strategies and 'stratified' in strategies:
            group_score = strategies['group_kfold']['mean_score']
            stratified_score = strategies['stratified']['mean_score']
            
            if stratified_score - group_score > 0.05:
                recommendations.append("Potential overfitting detected: Stratified CV significantly higher than Group CV")
        
        # Check for distribution shift
        if 'adversarial' in strategies:
            adv_results = strategies['adversarial']
            if adv_results.get('shift_detected', False):
                recommendations.append("Distribution shift detected between train and test data")
        
        return recommendations


class StatisticalTester:
    """Statistical testing framework for model comparison."""
    
    def __init__(self, confidence_level: float = 0.95):
        self.confidence_level = confidence_level
        self.alpha = 1 - confidence_level
    
    def compare_models(self, scores1: np.ndarray, scores2: np.ndarray, 
                      test_type: str = 'paired_ttest') -> Dict[str, Any]:
        """
        Compare two models using statistical tests.
        
        Args:
            scores1: Cross-validation scores for model 1
            scores2: Cross-validation scores for model 2
            test_type: Type of statistical test
            
        Returns:
            Statistical test results
        """
        if not STATS_AVAILABLE:
            logger.warning("Statistical testing libraries not available")
            return {'error': 'Statistical libraries not available'}
        
        results = {
            'test_type': test_type,
            'statistic': None,
            'p_value': None,
            'significant': False,
            'effect_size': None,
            'interpretation': ''
        }
        
        try:
            if test_type == 'paired_ttest':
                statistic, p_value = ttest_rel(scores1, scores2)
            elif test_type == 'wilcoxon':
                statistic, p_value = wilcoxon(scores1, scores2)
            else:
                raise ValueError(f"Unknown test type: {test_type}")
            
            results.update({
                'statistic': float(statistic),
                'p_value': float(p_value),
                'significant': p_value < self.alpha,
                'effect_size': self._calculate_effect_size(scores1, scores2)
            })
            
            results['interpretation'] = self._interpret_results(results)
            
        except Exception as e:
            results['error'] = str(e)
            logger.error(f"Statistical test error: {str(e)}")
        
        return results
    
    def _calculate_effect_size(self, scores1: np.ndarray, scores2: np.ndarray) -> float:
        """Calculate Cohen's d effect size."""
        diff = scores1 - scores2
        pooled_std = np.sqrt((scores1.var() + scores2.var()) / 2)
        
        if pooled_std == 0:
            return 0.0
        
        return diff.mean() / pooled_std
    
    def _interpret_results(self, results: Dict[str, Any]) -> str:
        """Interpret statistical test results."""
        if results.get('error'):
            return f"Error in statistical test: {results['error']}"
        
        p_value = results['p_value']
        effect_size = results['effect_size']
        
        significance = "significant" if results['significant'] else "not significant"
        
        if abs(effect_size) < 0.2:
            effect_desc = "negligible"
        elif abs(effect_size) < 0.5:
            effect_desc = "small"
        elif abs(effect_size) < 0.8:
            effect_desc = "medium"
        else:
            effect_desc = "large"
        
        return f"Difference is {significance} (p={p_value:.4f}) with {effect_desc} effect size ({effect_size:.3f})"
    
    def bootstrap_confidence_interval(self, scores: np.ndarray, 
                                    n_bootstrap: int = 1000) -> Tuple[float, float]:
        """Calculate bootstrap confidence interval."""
        bootstrap_means = []
        
        for _ in range(n_bootstrap):
            bootstrap_sample = np.random.choice(scores, size=len(scores), replace=True)
            bootstrap_means.append(bootstrap_sample.mean())
        
        bootstrap_means = np.array(bootstrap_means)
        lower = np.percentile(bootstrap_means, (1 - self.confidence_level) / 2 * 100)
        upper = np.percentile(bootstrap_means, (1 + self.confidence_level) / 2 * 100)
        
        return (lower, upper)


class PerformanceAnalyzer:
    """Comprehensive performance analysis and reporting."""
    
    def __init__(self):
        self.config = get_config()
    
    @timer
    def comprehensive_evaluation(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                y_proba: Optional[np.ndarray] = None,
                                class_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Perform comprehensive evaluation of model predictions.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Prediction probabilities (optional)
            class_names: Class names for reporting
            
        Returns:
            Comprehensive evaluation results
        """
        results = {
            'basic_metrics': self._calculate_basic_metrics(y_true, y_pred),
            'classification_report': self._get_classification_report(y_true, y_pred, class_names),
            'confusion_matrix': self._get_confusion_matrix(y_true, y_pred, class_names),
            'class_distribution': self._analyze_class_distribution(y_true, y_pred)
        }
        
        # Add probability-based metrics if available
        if y_proba is not None:
            results['probability_metrics'] = self._calculate_probability_metrics(y_true, y_proba)
            results['calibration_analysis'] = self._analyze_calibration(y_true, y_proba)
        
        return results
    
    def _calculate_basic_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate basic classification metrics."""
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted'),
            'f1_macro': f1_score(y_true, y_pred, average='macro'),
            'f1_micro': f1_score(y_true, y_pred, average='micro'),
            'precision_weighted': precision_score(y_true, y_pred, average='weighted'),
            'recall_weighted': recall_score(y_true, y_pred, average='weighted')
        }
    
    def _get_classification_report(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                  class_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """Get detailed classification report."""
        report = classification_report(
            y_true, y_pred, 
            target_names=class_names,
            output_dict=True,
            zero_division=0
        )
        return report
    
    def _get_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                             class_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """Get confusion matrix with analysis."""
        cm = confusion_matrix(y_true, y_pred)
        
        # Normalize confusion matrix
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        return {
            'matrix': cm.tolist(),
            'normalized_matrix': cm_normalized.tolist(),
            'class_names': class_names or [f'Class_{i}' for i in range(cm.shape[0])]
        }
    
    def _analyze_class_distribution(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
        """Analyze class distribution in true vs predicted labels."""
        true_dist = pd.Series(y_true).value_counts().to_dict()
        pred_dist = pd.Series(y_pred).value_counts().to_dict()
        
        return {
            'true_distribution': true_dist,
            'predicted_distribution': pred_dist,
            'distribution_shift': self._calculate_distribution_shift(true_dist, pred_dist)
        }
    
    def _calculate_distribution_shift(self, true_dist: Dict, pred_dist: Dict) -> float:
        """Calculate distribution shift between true and predicted labels."""
        all_classes = set(true_dist.keys()) | set(pred_dist.keys())
        
        shift = 0.0
        total_samples = sum(true_dist.values())
        
        for cls in all_classes:
            true_prop = true_dist.get(cls, 0) / total_samples
            pred_prop = pred_dist.get(cls, 0) / total_samples
            shift += abs(true_prop - pred_prop)
        
        return shift / 2  # Normalize to [0, 1]
    
    def _calculate_probability_metrics(self, y_true: np.ndarray, y_proba: np.ndarray) -> Dict[str, float]:
        """Calculate probability-based metrics."""
        metrics = {}
        
        try:
            # For binary classification
            if y_proba.shape[1] == 2:
                metrics['roc_auc'] = roc_auc_score(y_true, y_proba[:, 1])
                metrics['average_precision'] = average_precision_score(y_true, y_proba[:, 1])
            else:
                # For multiclass
                metrics['roc_auc_ovr'] = roc_auc_score(y_true, y_proba, multi_class='ovr')
                metrics['roc_auc_ovo'] = roc_auc_score(y_true, y_proba, multi_class='ovo')
            
            # Log loss
            metrics['log_loss'] = log_loss(y_true, y_proba)
            
        except Exception as e:
            logger.warning(f"Error calculating probability metrics: {str(e)}")
        
        return metrics
    
    def _analyze_calibration(self, y_true: np.ndarray, y_proba: np.ndarray) -> Dict[str, Any]:
        """Analyze probability calibration."""
        calibration_results = {}
        
        try:
            # For binary classification
            if y_proba.shape[1] == 2:
                fraction_of_positives, mean_predicted_value = calibration_curve(
                    y_true, y_proba[:, 1], n_bins=10
                )
                
                calibration_results = {
                    'fraction_of_positives': fraction_of_positives.tolist(),
                    'mean_predicted_value': mean_predicted_value.tolist(),
                    'calibration_error': np.mean(np.abs(fraction_of_positives - mean_predicted_value))
                }
        
        except Exception as e:
            logger.warning(f"Error in calibration analysis: {str(e)}")
            calibration_results['error'] = str(e)
        
        return calibration_results


def evaluate_model_performance(model: BaseEstimator, X_test: Union[np.ndarray, csr_matrix], 
                              y_test: np.ndarray, class_names: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Evaluate model performance on test data.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        class_names: Class names for reporting
        
    Returns:
        Comprehensive evaluation results
    """
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Get probabilities if available
    y_proba = None
    if hasattr(model, 'predict_proba'):
        try:
            y_proba = model.predict_proba(X_test)
        except Exception as e:
            logger.warning(f"Could not get prediction probabilities: {str(e)}")
    
    # Perform comprehensive evaluation
    analyzer = PerformanceAnalyzer()
    results = analyzer.comprehensive_evaluation(y_test, y_pred, y_proba, class_names)
    
    return results
