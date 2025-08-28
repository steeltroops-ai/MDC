"""
Statistical Testing Framework for Make Data Count ML Project

This module provides comprehensive statistical testing capabilities for model comparison,
significance testing, and confidence interval estimation following PhD-level standards.

Author: ML Enhancement Team
Date: 2024
"""

import logging
from typing import Dict, List, Optional, Tuple, Any, Union
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import ttest_rel, wilcoxon, mannwhitneyu, kruskal
import matplotlib.pyplot as plt
import seaborn as sns

# Statistical testing libraries
try:
    from statsmodels.stats.contingency_tables import mcnemar
    from statsmodels.stats.multitest import multipletests
    from statsmodels.stats.power import ttest_power
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    warnings.warn("Statsmodels not available. Some statistical tests will be limited.")

from config import get_config
from utils import timer, safe_execute
from visualization import PublicationPlotter

# Configure logging
logger = logging.getLogger(__name__)


class StatisticalTester:
    """
    Comprehensive statistical testing framework for ML model comparison.
    
    Implements multiple statistical tests with proper corrections for multiple comparisons
    and comprehensive reporting following academic standards.
    """
    
    def __init__(self, confidence_level: float = 0.95, random_state: int = 42):
        self.confidence_level = confidence_level
        self.alpha = 1 - confidence_level
        self.random_state = random_state
        self.test_results_ = {}
        
    @timer
    def paired_ttest(self, scores1: np.ndarray, scores2: np.ndarray, 
                     model1_name: str = "Model 1", model2_name: str = "Model 2") -> Dict[str, Any]:
        """
        Perform paired t-test between two sets of cross-validation scores.
        
        Args:
            scores1: CV scores for first model
            scores2: CV scores for second model
            model1_name: Name of first model
            model2_name: Name of second model
            
        Returns:
            Dictionary with test results
        """
        if len(scores1) != len(scores2):
            raise ValueError("Score arrays must have the same length")
        
        # Perform paired t-test
        statistic, p_value = ttest_rel(scores1, scores2)
        
        # Calculate effect size (Cohen's d)
        diff = scores1 - scores2
        pooled_std = np.sqrt((np.var(scores1, ddof=1) + np.var(scores2, ddof=1)) / 2)
        cohens_d = np.mean(diff) / pooled_std if pooled_std > 0 else 0
        
        # Calculate confidence interval for the difference
        diff_mean = np.mean(diff)
        diff_std = np.std(diff, ddof=1)
        diff_se = diff_std / np.sqrt(len(diff))
        
        t_critical = stats.t.ppf((1 + self.confidence_level) / 2, len(diff) - 1)
        ci_lower = diff_mean - t_critical * diff_se
        ci_upper = diff_mean + t_critical * diff_se
        
        results = {
            'test_type': 'paired_ttest',
            'model1_name': model1_name,
            'model2_name': model2_name,
            'statistic': float(statistic),
            'p_value': float(p_value),
            'degrees_freedom': len(scores1) - 1,
            'significant': p_value < self.alpha,
            'effect_size': float(cohens_d),
            'mean_difference': float(diff_mean),
            'confidence_interval': (float(ci_lower), float(ci_upper)),
            'interpretation': self._interpret_ttest_results(p_value, cohens_d, model1_name, model2_name)
        }
        
        logger.info(f"Paired t-test: {model1_name} vs {model2_name}")
        logger.info(f"  p-value: {p_value:.6f}, Effect size: {cohens_d:.3f}")
        logger.info(f"  Significant: {'Yes' if results['significant'] else 'No'}")
        
        return results
    
    @timer
    def wilcoxon_test(self, scores1: np.ndarray, scores2: np.ndarray,
                      model1_name: str = "Model 1", model2_name: str = "Model 2") -> Dict[str, Any]:
        """
        Perform Wilcoxon signed-rank test (non-parametric alternative to paired t-test).
        
        Args:
            scores1: CV scores for first model
            scores2: CV scores for second model
            model1_name: Name of first model
            model2_name: Name of second model
            
        Returns:
            Dictionary with test results
        """
        if len(scores1) != len(scores2):
            raise ValueError("Score arrays must have the same length")
        
        # Perform Wilcoxon signed-rank test
        statistic, p_value = wilcoxon(scores1, scores2, alternative='two-sided')
        
        # Calculate effect size (r = Z / sqrt(N))
        n = len(scores1)
        z_score = stats.norm.ppf(1 - p_value/2)  # Approximate Z from p-value
        effect_size_r = abs(z_score) / np.sqrt(n)
        
        results = {
            'test_type': 'wilcoxon_signed_rank',
            'model1_name': model1_name,
            'model2_name': model2_name,
            'statistic': float(statistic),
            'p_value': float(p_value),
            'n_pairs': n,
            'significant': p_value < self.alpha,
            'effect_size_r': float(effect_size_r),
            'median_difference': float(np.median(scores1 - scores2)),
            'interpretation': self._interpret_wilcoxon_results(p_value, effect_size_r, model1_name, model2_name)
        }
        
        logger.info(f"Wilcoxon test: {model1_name} vs {model2_name}")
        logger.info(f"  p-value: {p_value:.6f}, Effect size (r): {effect_size_r:.3f}")
        logger.info(f"  Significant: {'Yes' if results['significant'] else 'No'}")
        
        return results
    
    @timer
    def mcnemar_test(self, y_true: np.ndarray, y_pred1: np.ndarray, y_pred2: np.ndarray,
                     model1_name: str = "Model 1", model2_name: str = "Model 2") -> Dict[str, Any]:
        """
        Perform McNemar's test for comparing classifier disagreements.
        
        Args:
            y_true: True labels
            y_pred1: Predictions from first model
            y_pred2: Predictions from second model
            model1_name: Name of first model
            model2_name: Name of second model
            
        Returns:
            Dictionary with test results
        """
        if not STATSMODELS_AVAILABLE:
            logger.warning("Statsmodels not available. McNemar test not performed.")
            return {'error': 'Statsmodels not available'}
        
        # Create contingency table
        correct1 = (y_pred1 == y_true)
        correct2 = (y_pred2 == y_true)
        
        # McNemar table: [[both_correct, model1_correct_model2_wrong],
        #                 [model1_wrong_model2_correct, both_wrong]]
        both_correct = np.sum(correct1 & correct2)
        model1_only = np.sum(correct1 & ~correct2)
        model2_only = np.sum(~correct1 & correct2)
        both_wrong = np.sum(~correct1 & ~correct2)
        
        contingency_table = np.array([[both_correct, model1_only],
                                     [model2_only, both_wrong]])
        
        # Perform McNemar test
        result = mcnemar(contingency_table, exact=True)
        
        results = {
            'test_type': 'mcnemar',
            'model1_name': model1_name,
            'model2_name': model2_name,
            'statistic': float(result.statistic),
            'p_value': float(result.pvalue),
            'contingency_table': contingency_table.tolist(),
            'significant': result.pvalue < self.alpha,
            'model1_only_correct': int(model1_only),
            'model2_only_correct': int(model2_only),
            'interpretation': self._interpret_mcnemar_results(result.pvalue, model1_only, model2_only, 
                                                            model1_name, model2_name)
        }
        
        logger.info(f"McNemar test: {model1_name} vs {model2_name}")
        logger.info(f"  p-value: {result.pvalue:.6f}")
        logger.info(f"  {model1_name} only correct: {model1_only}, {model2_name} only correct: {model2_only}")
        
        return results
    
    @timer
    def bootstrap_confidence_interval(self, scores: np.ndarray, n_bootstrap: int = 1000,
                                     statistic_func: callable = np.mean) -> Dict[str, Any]:
        """
        Calculate bootstrap confidence interval for a statistic.
        
        Args:
            scores: Array of scores
            n_bootstrap: Number of bootstrap samples
            statistic_func: Function to calculate statistic (default: mean)
            
        Returns:
            Dictionary with confidence interval results
        """
        np.random.seed(self.random_state)
        
        bootstrap_stats = []
        n_samples = len(scores)
        
        for _ in range(n_bootstrap):
            bootstrap_sample = np.random.choice(scores, size=n_samples, replace=True)
            bootstrap_stat = statistic_func(bootstrap_sample)
            bootstrap_stats.append(bootstrap_stat)
        
        bootstrap_stats = np.array(bootstrap_stats)
        
        # Calculate confidence interval
        alpha_half = (1 - self.confidence_level) / 2
        ci_lower = np.percentile(bootstrap_stats, alpha_half * 100)
        ci_upper = np.percentile(bootstrap_stats, (1 - alpha_half) * 100)
        
        original_stat = statistic_func(scores)
        
        results = {
            'method': 'bootstrap',
            'statistic': float(original_stat),
            'confidence_interval': (float(ci_lower), float(ci_upper)),
            'confidence_level': self.confidence_level,
            'n_bootstrap': n_bootstrap,
            'bootstrap_std': float(np.std(bootstrap_stats)),
            'bootstrap_mean': float(np.mean(bootstrap_stats)),
            'bias': float(np.mean(bootstrap_stats) - original_stat)
        }
        
        logger.info(f"Bootstrap CI: {original_stat:.4f} [{ci_lower:.4f}, {ci_upper:.4f}]")
        
        return results
    
    @timer
    def multiple_comparison_correction(self, p_values: List[float], 
                                      method: str = 'bonferroni') -> Dict[str, Any]:
        """
        Apply multiple comparison correction to p-values.
        
        Args:
            p_values: List of p-values to correct
            method: Correction method ('bonferroni', 'holm', 'fdr_bh')
            
        Returns:
            Dictionary with corrected results
        """
        if not STATSMODELS_AVAILABLE:
            logger.warning("Statsmodels not available. Using simple Bonferroni correction.")
            corrected_p = np.array(p_values) * len(p_values)
            corrected_p = np.minimum(corrected_p, 1.0)
            significant = corrected_p < self.alpha
            
            return {
                'method': 'bonferroni_simple',
                'original_p_values': p_values,
                'corrected_p_values': corrected_p.tolist(),
                'significant': significant.tolist(),
                'n_comparisons': len(p_values),
                'n_significant': int(np.sum(significant))
            }
        
        # Use statsmodels for comprehensive correction
        reject, corrected_p, alpha_sidak, alpha_bonf = multipletests(
            p_values, alpha=self.alpha, method=method
        )
        
        results = {
            'method': method,
            'original_p_values': p_values,
            'corrected_p_values': corrected_p.tolist(),
            'significant': reject.tolist(),
            'corrected_alpha': float(alpha_bonf if method == 'bonferroni' else alpha_sidak),
            'n_comparisons': len(p_values),
            'n_significant': int(np.sum(reject))
        }
        
        logger.info(f"Multiple comparison correction ({method}): "
                   f"{results['n_significant']}/{len(p_values)} significant")
        
        return results
    
    @timer
    def power_analysis(self, effect_size: float, n_samples: int, alpha: float = None) -> Dict[str, Any]:
        """
        Perform statistical power analysis.
        
        Args:
            effect_size: Expected effect size (Cohen's d)
            n_samples: Sample size
            alpha: Significance level (default: self.alpha)
            
        Returns:
            Dictionary with power analysis results
        """
        if alpha is None:
            alpha = self.alpha
        
        if not STATSMODELS_AVAILABLE:
            logger.warning("Statsmodels not available. Power analysis not performed.")
            return {'error': 'Statsmodels not available'}
        
        # Calculate statistical power
        power = ttest_power(effect_size, n_samples, alpha, alternative='two-sided')
        
        # Calculate minimum sample size for 80% power
        min_n_80 = ttest_power(effect_size, None, alpha, power=0.8, alternative='two-sided')
        
        # Calculate minimum sample size for 90% power
        min_n_90 = ttest_power(effect_size, None, alpha, power=0.9, alternative='two-sided')
        
        results = {
            'effect_size': float(effect_size),
            'n_samples': int(n_samples),
            'alpha': float(alpha),
            'power': float(power),
            'min_n_for_80_power': int(np.ceil(min_n_80)) if min_n_80 is not None else None,
            'min_n_for_90_power': int(np.ceil(min_n_90)) if min_n_90 is not None else None,
            'adequate_power': power >= 0.8
        }
        
        logger.info(f"Power analysis: Effect size={effect_size:.3f}, n={n_samples}, Power={power:.3f}")
        
        return results
    
    def _interpret_ttest_results(self, p_value: float, effect_size: float, 
                                model1_name: str, model2_name: str) -> str:
        """Interpret paired t-test results."""
        significance = "significant" if p_value < self.alpha else "not significant"
        
        if abs(effect_size) < 0.2:
            effect_desc = "negligible"
        elif abs(effect_size) < 0.5:
            effect_desc = "small"
        elif abs(effect_size) < 0.8:
            effect_desc = "medium"
        else:
            effect_desc = "large"
        
        direction = model1_name if effect_size > 0 else model2_name
        
        return (f"The difference between {model1_name} and {model2_name} is {significance} "
                f"(p={p_value:.4f}) with a {effect_desc} effect size (d={effect_size:.3f}). "
                f"{direction} performs better on average.")
    
    def _interpret_wilcoxon_results(self, p_value: float, effect_size: float,
                                   model1_name: str, model2_name: str) -> str:
        """Interpret Wilcoxon test results."""
        significance = "significant" if p_value < self.alpha else "not significant"
        
        if effect_size < 0.1:
            effect_desc = "negligible"
        elif effect_size < 0.3:
            effect_desc = "small"
        elif effect_size < 0.5:
            effect_desc = "medium"
        else:
            effect_desc = "large"
        
        return (f"The non-parametric comparison between {model1_name} and {model2_name} "
                f"is {significance} (p={p_value:.4f}) with a {effect_desc} effect size (r={effect_size:.3f}).")
    
    def _interpret_mcnemar_results(self, p_value: float, model1_only: int, model2_only: int,
                                  model1_name: str, model2_name: str) -> str:
        """Interpret McNemar test results."""
        significance = "significant" if p_value < self.alpha else "not significant"
        
        if model1_only > model2_only:
            better_model = model1_name
            difference = model1_only - model2_only
        else:
            better_model = model2_name
            difference = model2_only - model1_only
        
        return (f"The disagreement pattern between {model1_name} and {model2_name} "
                f"is {significance} (p={p_value:.4f}). {better_model} correctly classifies "
                f"{difference} more cases where the other model fails.")


class ComprehensiveModelComparison:
    """
    Comprehensive framework for comparing multiple ML models with statistical rigor.
    """
    
    def __init__(self, confidence_level: float = 0.95):
        self.tester = StatisticalTester(confidence_level=confidence_level)
        self.results_ = {}
        self.comparison_matrix_ = None
        
    @timer
    def compare_all_models(self, model_scores: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """
        Compare all pairs of models with comprehensive statistical testing.
        
        Args:
            model_scores: Dictionary mapping model names to CV score arrays
            
        Returns:
            Comprehensive comparison results
        """
        model_names = list(model_scores.keys())
        n_models = len(model_names)
        
        if n_models < 2:
            raise ValueError("Need at least 2 models for comparison")
        
        # Pairwise comparisons
        pairwise_results = {}
        p_values = []
        
        for i in range(n_models):
            for j in range(i + 1, n_models):
                model1, model2 = model_names[i], model_names[j]
                scores1, scores2 = model_scores[model1], model_scores[model2]
                
                # Paired t-test
                ttest_result = self.tester.paired_ttest(scores1, scores2, model1, model2)
                
                # Wilcoxon test
                wilcoxon_result = self.tester.wilcoxon_test(scores1, scores2, model1, model2)
                
                comparison_key = f"{model1}_vs_{model2}"
                pairwise_results[comparison_key] = {
                    'ttest': ttest_result,
                    'wilcoxon': wilcoxon_result
                }
                
                p_values.append(ttest_result['p_value'])
        
        # Multiple comparison correction
        correction_result = self.tester.multiple_comparison_correction(p_values, method='holm')
        
        # Create comparison matrix
        self.comparison_matrix_ = self._create_comparison_matrix(model_names, pairwise_results)
        
        # Overall results
        self.results_ = {
            'model_names': model_names,
            'n_models': n_models,
            'pairwise_comparisons': pairwise_results,
            'multiple_comparison_correction': correction_result,
            'comparison_matrix': self.comparison_matrix_,
            'best_model': self._identify_best_model(model_scores),
            'summary': self._generate_comparison_summary(pairwise_results, correction_result)
        }
        
        return self.results_
    
    def _create_comparison_matrix(self, model_names: List[str], 
                                 pairwise_results: Dict[str, Any]) -> pd.DataFrame:
        """Create matrix showing pairwise comparison results."""
        n_models = len(model_names)
        matrix = np.zeros((n_models, n_models))
        
        for i, model1 in enumerate(model_names):
            for j, model2 in enumerate(model_names):
                if i == j:
                    matrix[i, j] = 0.5  # Same model
                elif i < j:
                    key = f"{model1}_vs_{model2}"
                    if key in pairwise_results:
                        # 1 if model1 significantly better, 0 if model2 significantly better, 0.5 if no difference
                        ttest_result = pairwise_results[key]['ttest']
                        if ttest_result['significant']:
                            matrix[i, j] = 1.0 if ttest_result['effect_size'] > 0 else 0.0
                        else:
                            matrix[i, j] = 0.5
                else:
                    matrix[i, j] = 1.0 - matrix[j, i]  # Symmetric
        
        return pd.DataFrame(matrix, index=model_names, columns=model_names)
    
    def _identify_best_model(self, model_scores: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """Identify the best performing model."""
        mean_scores = {name: np.mean(scores) for name, scores in model_scores.items()}
        best_model_name = max(mean_scores.keys(), key=lambda k: mean_scores[k])
        
        return {
            'name': best_model_name,
            'mean_score': mean_scores[best_model_name],
            'scores': model_scores[best_model_name].tolist()
        }
    
    def _generate_comparison_summary(self, pairwise_results: Dict[str, Any],
                                   correction_result: Dict[str, Any]) -> str:
        """Generate human-readable comparison summary."""
        n_comparisons = len(pairwise_results)
        n_significant = correction_result['n_significant']
        
        summary = f"Performed {n_comparisons} pairwise comparisons.\n"
        summary += f"After multiple comparison correction: {n_significant}/{n_comparisons} significant differences.\n"
        
        # List significant differences
        significant_pairs = []
        for i, (key, results) in enumerate(pairwise_results.items()):
            if correction_result['significant'][i]:
                ttest_result = results['ttest']
                model1, model2 = ttest_result['model1_name'], ttest_result['model2_name']
                better_model = model1 if ttest_result['effect_size'] > 0 else model2
                significant_pairs.append(f"{better_model} > {model1 if better_model == model2 else model2}")
        
        if significant_pairs:
            summary += f"Significant differences: {', '.join(significant_pairs)}"
        else:
            summary += "No significant differences found after correction."
        
        return summary
    
    def plot_comparison_matrix(self, save_path: Optional[str] = None) -> plt.Figure:
        """Plot the model comparison matrix."""
        if self.comparison_matrix_ is None:
            raise ValueError("No comparison results available. Run compare_all_models first.")
        
        plotter = PublicationPlotter()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Create heatmap
        sns.heatmap(self.comparison_matrix_, annot=True, cmap='RdYlBu_r', center=0.5,
                   square=True, ax=ax, cbar_kws={'label': 'Comparison Score'})
        
        ax.set_title('Model Comparison Matrix\n(1.0 = Row model significantly better, 0.0 = Column model significantly better)',
                    fontsize=14, fontweight='bold')
        ax.set_xlabel('Models', fontsize=12)
        ax.set_ylabel('Models', fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Comparison matrix saved to {save_path}")
        
        return fig


def perform_comprehensive_statistical_analysis(model_scores: Dict[str, np.ndarray],
                                              confidence_level: float = 0.95) -> Dict[str, Any]:
    """
    Perform comprehensive statistical analysis of model performance.
    
    Args:
        model_scores: Dictionary mapping model names to CV score arrays
        confidence_level: Confidence level for statistical tests
        
    Returns:
        Comprehensive statistical analysis results
    """
    comparator = ComprehensiveModelComparison(confidence_level=confidence_level)
    results = comparator.compare_all_models(model_scores)
    
    # Add individual model statistics
    tester = StatisticalTester(confidence_level=confidence_level)
    
    for model_name, scores in model_scores.items():
        bootstrap_ci = tester.bootstrap_confidence_interval(scores)
        results[f'{model_name}_bootstrap_ci'] = bootstrap_ci
    
    return results


if __name__ == "__main__":
    # Example usage
    logger.info("Statistical testing framework loaded successfully")
    
    # Create sample data for testing
    np.random.seed(42)
    model_scores = {
        'Model_A': np.random.normal(0.85, 0.05, 10),
        'Model_B': np.random.normal(0.82, 0.04, 10),
        'Model_C': np.random.normal(0.80, 0.06, 10)
    }
    
    # Test comprehensive analysis
    results = perform_comprehensive_statistical_analysis(model_scores)
    print("Statistical analysis completed successfully")
    print(f"Best model: {results['best_model']['name']}")
    print(f"Summary: {results['summary']}")
