"""
Privacy and Ethics Framework for Make Data Count ML Project

This module implements comprehensive privacy protection, ethical guidelines,
and bias detection mechanisms following enterprise compliance standards.

Author: ML Enhancement Team
Date: 2024
"""

import logging
from typing import Dict, List, Optional, Tuple, Any, Union
import warnings
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.base import BaseEstimator, TransformerMixin

from config import get_config
from utils import timer, safe_execute

# Configure logging
logger = logging.getLogger(__name__)


class DataAnonymizer(BaseEstimator, TransformerMixin):
    """
    Data anonymization framework for protecting sensitive information
    in scientific articles and dataset references.
    """
    
    def __init__(self, anonymization_level: str = 'standard'):
        """
        Initialize data anonymizer.
        
        Args:
            anonymization_level: Level of anonymization ('minimal', 'standard', 'strict')
        """
        self.anonymization_level = anonymization_level
        self.anonymization_rules = self._initialize_rules()
        self.fitted = False
        
    def _initialize_rules(self) -> Dict[str, Any]:
        """Initialize anonymization rules based on level."""
        base_rules = {
            'email_pattern': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            'phone_pattern': r'(\+\d{1,3}[-.\s]?)?\(?\d{1,4}\)?[-.\s]?\d{1,4}[-.\s]?\d{1,9}',
            'doi_pattern': r'(doi:\s*|https?://(?:dx\.)?doi\.org/)?(10\.\d+/[^\s]+)',
            'url_pattern': r'https?://[^\s]+',
            'author_pattern': r'\b[A-Z][a-z]+,?\s+[A-Z]\.?\s*[A-Z]?\.?\b',
            'institution_pattern': r'\b(University|Institute|College|Laboratory|Lab)\s+of\s+[A-Z][a-z]+\b'
        }
        
        if self.anonymization_level == 'minimal':
            return {
                'email_pattern': base_rules['email_pattern'],
                'phone_pattern': base_rules['phone_pattern']
            }
        elif self.anonymization_level == 'standard':
            return base_rules
        else:  # strict
            strict_rules = base_rules.copy()
            strict_rules.update({
                'date_pattern': r'\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b',
                'number_pattern': r'\b\d{4,}\b',  # Long numbers that might be IDs
                'location_pattern': r'\b[A-Z][a-z]+,\s*[A-Z]{2,}\b'  # City, State/Country
            })
            return strict_rules
    
    def fit(self, X, y=None):
        """Fit the anonymizer (learn patterns if needed)."""
        self.fitted = True
        return self
    
    def transform(self, X: List[str]) -> List[str]:
        """
        Apply anonymization to text data.
        
        Args:
            X: List of text strings to anonymize
            
        Returns:
            List of anonymized text strings
        """
        if not self.fitted:
            raise ValueError("Anonymizer must be fitted before transform")
        
        anonymized_texts = []
        
        for text in X:
            if not isinstance(text, str):
                text = str(text) if text is not None else ""
            
            anonymized_text = self._anonymize_text(text)
            anonymized_texts.append(anonymized_text)
        
        return anonymized_texts
    
    def _anonymize_text(self, text: str) -> str:
        """Apply anonymization rules to a single text."""
        anonymized = text
        
        # Apply each anonymization rule
        for rule_name, pattern in self.anonymization_rules.items():
            if rule_name == 'email_pattern':
                anonymized = re.sub(pattern, '[EMAIL_REDACTED]', anonymized)
            elif rule_name == 'phone_pattern':
                anonymized = re.sub(pattern, '[PHONE_REDACTED]', anonymized)
            elif rule_name == 'doi_pattern':
                # Preserve DOI structure but anonymize specific identifier
                def doi_replacer(match):
                    doi_prefix = match.group(1) or ''
                    doi_suffix = match.group(2)
                    # Hash the DOI suffix for consistent anonymization
                    hashed = hashlib.md5(doi_suffix.encode()).hexdigest()[:8]
                    return f"{doi_prefix}10.XXXX/{hashed}"
                anonymized = re.sub(pattern, doi_replacer, anonymized)
            elif rule_name == 'url_pattern':
                anonymized = re.sub(pattern, '[URL_REDACTED]', anonymized)
            elif rule_name == 'author_pattern':
                anonymized = re.sub(pattern, '[AUTHOR_REDACTED]', anonymized)
            elif rule_name == 'institution_pattern':
                anonymized = re.sub(pattern, '[INSTITUTION_REDACTED]', anonymized)
            elif rule_name == 'date_pattern':
                anonymized = re.sub(pattern, '[DATE_REDACTED]', anonymized)
            elif rule_name == 'number_pattern':
                anonymized = re.sub(pattern, '[NUMBER_REDACTED]', anonymized)
            elif rule_name == 'location_pattern':
                anonymized = re.sub(pattern, '[LOCATION_REDACTED]', anonymized)
        
        return anonymized
    
    def get_anonymization_report(self, original_texts: List[str], 
                                anonymized_texts: List[str]) -> Dict[str, Any]:
        """Generate report on anonymization applied."""
        total_texts = len(original_texts)
        
        # Count anonymizations by type
        anonymization_counts = {rule: 0 for rule in self.anonymization_rules.keys()}
        
        for orig, anon in zip(original_texts, anonymized_texts):
            for rule_name in self.anonymization_rules.keys():
                redaction_marker = self._get_redaction_marker(rule_name)
                if redaction_marker in anon:
                    anonymization_counts[rule_name] += 1
        
        return {
            'total_texts': total_texts,
            'anonymization_level': self.anonymization_level,
            'anonymization_counts': anonymization_counts,
            'texts_modified': sum(1 for orig, anon in zip(original_texts, anonymized_texts) 
                                if orig != anon),
            'modification_rate': sum(1 for orig, anon in zip(original_texts, anonymized_texts) 
                                   if orig != anon) / total_texts if total_texts > 0 else 0
        }
    
    def _get_redaction_marker(self, rule_name: str) -> str:
        """Get the redaction marker for a rule."""
        markers = {
            'email_pattern': '[EMAIL_REDACTED]',
            'phone_pattern': '[PHONE_REDACTED]',
            'url_pattern': '[URL_REDACTED]',
            'author_pattern': '[AUTHOR_REDACTED]',
            'institution_pattern': '[INSTITUTION_REDACTED]',
            'date_pattern': '[DATE_REDACTED]',
            'number_pattern': '[NUMBER_REDACTED]',
            'location_pattern': '[LOCATION_REDACTED]'
        }
        return markers.get(rule_name, '[REDACTED]')


class BiasDetector:
    """
    Comprehensive bias detection framework for ML models.
    
    Detects various types of bias including demographic, temporal,
    and domain-specific biases in model predictions.
    """
    
    def __init__(self):
        self.bias_metrics = {}
        self.fairness_thresholds = {
            'demographic_parity': 0.1,  # Max difference in positive prediction rates
            'equalized_odds': 0.1,      # Max difference in TPR/FPR
            'calibration_error': 0.05   # Max calibration error difference
        }
    
    @timer
    def detect_demographic_bias(self, y_true: np.ndarray, y_pred: np.ndarray, 
                               sensitive_attributes: np.ndarray,
                               attribute_name: str = 'sensitive_attribute') -> Dict[str, Any]:
        """
        Detect demographic bias across different groups.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            sensitive_attributes: Sensitive attribute values (e.g., domain, institution)
            attribute_name: Name of the sensitive attribute
            
        Returns:
            Bias detection results
        """
        unique_groups = np.unique(sensitive_attributes)
        group_metrics = {}
        
        for group in unique_groups:
            mask = sensitive_attributes == group
            if np.sum(mask) == 0:
                continue
            
            group_y_true = y_true[mask]
            group_y_pred = y_pred[mask]
            
            # Calculate metrics for this group
            group_metrics[str(group)] = self._calculate_group_metrics(group_y_true, group_y_pred)
        
        # Calculate bias metrics
        bias_results = {
            'attribute_name': attribute_name,
            'groups': list(group_metrics.keys()),
            'group_metrics': group_metrics,
            'demographic_parity': self._calculate_demographic_parity(group_metrics),
            'equalized_odds': self._calculate_equalized_odds(group_metrics),
            'bias_detected': False,
            'bias_summary': []
        }
        
        # Check for bias
        dp_violation = bias_results['demographic_parity']['max_difference'] > self.fairness_thresholds['demographic_parity']
        eo_violation = bias_results['equalized_odds']['max_tpr_difference'] > self.fairness_thresholds['equalized_odds']
        
        bias_results['bias_detected'] = dp_violation or eo_violation
        
        if dp_violation:
            bias_results['bias_summary'].append(f"Demographic parity violation: {bias_results['demographic_parity']['max_difference']:.3f}")
        
        if eo_violation:
            bias_results['bias_summary'].append(f"Equalized odds violation: {bias_results['equalized_odds']['max_tpr_difference']:.3f}")
        
        logger.info(f"Demographic bias analysis for {attribute_name}: "
                   f"{'Bias detected' if bias_results['bias_detected'] else 'No significant bias'}")
        
        return bias_results
    
    def _calculate_group_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate performance metrics for a specific group."""
        if len(y_true) == 0:
            return {'error': 'Empty group'}
        
        # Basic metrics
        accuracy = np.mean(y_true == y_pred)
        
        # For multi-class, calculate metrics for each class
        unique_classes = np.unique(np.concatenate([y_true, y_pred]))
        
        if len(unique_classes) == 2:
            # Binary classification metrics
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=unique_classes).ravel()
            
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tpr
            
            positive_rate = np.mean(y_pred == unique_classes[1])  # Assuming second class is positive
            
            return {
                'n_samples': len(y_true),
                'accuracy': accuracy,
                'tpr': tpr,
                'fpr': fpr,
                'precision': precision,
                'recall': recall,
                'positive_prediction_rate': positive_rate
            }
        else:
            # Multi-class metrics (simplified)
            positive_rate = np.mean(y_pred == unique_classes[0])  # Use first class as reference
            
            return {
                'n_samples': len(y_true),
                'accuracy': accuracy,
                'positive_prediction_rate': positive_rate
            }
    
    def _calculate_demographic_parity(self, group_metrics: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
        """Calculate demographic parity metrics."""
        positive_rates = []
        
        for group, metrics in group_metrics.items():
            if 'positive_prediction_rate' in metrics:
                positive_rates.append(metrics['positive_prediction_rate'])
        
        if len(positive_rates) < 2:
            return {'error': 'Need at least 2 groups for comparison'}
        
        max_rate = max(positive_rates)
        min_rate = min(positive_rates)
        
        return {
            'positive_rates': positive_rates,
            'max_difference': max_rate - min_rate,
            'ratio': max_rate / min_rate if min_rate > 0 else float('inf'),
            'violation': (max_rate - min_rate) > self.fairness_thresholds['demographic_parity']
        }
    
    def _calculate_equalized_odds(self, group_metrics: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
        """Calculate equalized odds metrics."""
        tprs = []
        fprs = []
        
        for group, metrics in group_metrics.items():
            if 'tpr' in metrics and 'fpr' in metrics:
                tprs.append(metrics['tpr'])
                fprs.append(metrics['fpr'])
        
        if len(tprs) < 2:
            return {'error': 'Need at least 2 groups with TPR/FPR metrics'}
        
        max_tpr_diff = max(tprs) - min(tprs)
        max_fpr_diff = max(fprs) - min(fprs)
        
        return {
            'tprs': tprs,
            'fprs': fprs,
            'max_tpr_difference': max_tpr_diff,
            'max_fpr_difference': max_fpr_diff,
            'tpr_violation': max_tpr_diff > self.fairness_thresholds['equalized_odds'],
            'fpr_violation': max_fpr_diff > self.fairness_thresholds['equalized_odds']
        }
    
    @timer
    def detect_temporal_bias(self, y_true: np.ndarray, y_pred: np.ndarray,
                            timestamps: np.ndarray) -> Dict[str, Any]:
        """
        Detect temporal bias in model predictions.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            timestamps: Timestamps for each sample
            
        Returns:
            Temporal bias analysis results
        """
        # Sort by timestamp
        sorted_indices = np.argsort(timestamps)
        sorted_y_true = y_true[sorted_indices]
        sorted_y_pred = y_pred[sorted_indices]
        sorted_timestamps = timestamps[sorted_indices]
        
        # Split into time periods (e.g., quartiles)
        n_periods = 4
        period_size = len(sorted_indices) // n_periods
        
        period_metrics = {}
        
        for i in range(n_periods):
            start_idx = i * period_size
            end_idx = (i + 1) * period_size if i < n_periods - 1 else len(sorted_indices)
            
            period_y_true = sorted_y_true[start_idx:end_idx]
            period_y_pred = sorted_y_pred[start_idx:end_idx]
            
            period_metrics[f'period_{i+1}'] = self._calculate_group_metrics(period_y_true, period_y_pred)
        
        # Analyze temporal trends
        accuracies = [metrics['accuracy'] for metrics in period_metrics.values() if 'accuracy' in metrics]
        
        # Simple trend analysis
        if len(accuracies) >= 2:
            trend_slope = (accuracies[-1] - accuracies[0]) / (len(accuracies) - 1)
        else:
            trend_slope = 0
        
        return {
            'n_periods': n_periods,
            'period_metrics': period_metrics,
            'accuracy_trend': {
                'accuracies': accuracies,
                'trend_slope': trend_slope,
                'degradation_detected': trend_slope < -0.05  # 5% degradation threshold
            },
            'temporal_bias_detected': abs(trend_slope) > 0.05
        }
    
    @timer
    def generate_bias_report(self, bias_results: List[Dict[str, Any]]) -> str:
        """Generate comprehensive bias analysis report."""
        report = "# Bias Detection Report\n\n"
        
        total_biases = sum(1 for result in bias_results if result.get('bias_detected', False))
        
        report += f"## Summary\n"
        report += f"- Total bias analyses: {len(bias_results)}\n"
        report += f"- Biases detected: {total_biases}\n"
        report += f"- Overall bias status: {'⚠️ BIAS DETECTED' if total_biases > 0 else '✅ NO SIGNIFICANT BIAS'}\n\n"
        
        for i, result in enumerate(bias_results, 1):
            report += f"## Analysis {i}: {result.get('attribute_name', 'Unknown')}\n"
            
            if result.get('bias_detected', False):
                report += f"**Status**: ⚠️ Bias detected\n"
                report += f"**Issues**:\n"
                for issue in result.get('bias_summary', []):
                    report += f"- {issue}\n"
            else:
                report += f"**Status**: ✅ No significant bias\n"
            
            if 'groups' in result:
                report += f"**Groups analyzed**: {', '.join(result['groups'])}\n"
            
            report += "\n"
        
        return report


class EthicsFramework:
    """
    Comprehensive ethics framework for ML research and deployment.
    """
    
    def __init__(self):
        self.ethical_guidelines = self._initialize_guidelines()
        self.compliance_checklist = self._initialize_compliance_checklist()
    
    def _initialize_guidelines(self) -> Dict[str, List[str]]:
        """Initialize ethical guidelines."""
        return {
            'data_usage': [
                'Ensure proper consent for data usage',
                'Respect data subject privacy rights',
                'Minimize data collection to necessary purposes',
                'Implement data retention policies',
                'Provide data deletion mechanisms'
            ],
            'algorithmic_fairness': [
                'Test for bias across different demographic groups',
                'Ensure equitable treatment of all users',
                'Provide transparency in decision-making processes',
                'Implement bias mitigation strategies',
                'Regular fairness audits'
            ],
            'transparency': [
                'Document model limitations and assumptions',
                'Provide clear explanations of model decisions',
                'Make methodology publicly available',
                'Disclose potential conflicts of interest',
                'Enable reproducibility of results'
            ],
            'accountability': [
                'Establish clear responsibility chains',
                'Implement audit trails for decisions',
                'Provide mechanisms for appeal/correction',
                'Regular model performance monitoring',
                'Incident response procedures'
            ]
        }
    
    def _initialize_compliance_checklist(self) -> Dict[str, Dict[str, bool]]:
        """Initialize compliance checklist."""
        return {
            'gdpr_compliance': {
                'data_minimization': False,
                'consent_management': False,
                'right_to_deletion': False,
                'data_portability': False,
                'privacy_by_design': False
            },
            'research_ethics': {
                'irb_approval': False,
                'informed_consent': False,
                'risk_assessment': False,
                'benefit_analysis': False,
                'participant_protection': False
            },
            'algorithmic_accountability': {
                'bias_testing': False,
                'fairness_metrics': False,
                'transparency_documentation': False,
                'audit_procedures': False,
                'appeal_mechanisms': False
            }
        }
    
    def assess_ethical_compliance(self, project_details: Dict[str, Any]) -> Dict[str, Any]:
        """
        Assess ethical compliance of the ML project.
        
        Args:
            project_details: Dictionary with project information
            
        Returns:
            Compliance assessment results
        """
        assessment = {
            'overall_compliance': 'pending',
            'compliance_scores': {},
            'recommendations': [],
            'critical_issues': [],
            'compliance_checklist': self.compliance_checklist.copy()
        }
        
        # Assess each compliance area
        for area, checklist in self.compliance_checklist.items():
            score = self._assess_compliance_area(area, project_details)
            assessment['compliance_scores'][area] = score
            
            if score < 0.7:  # 70% threshold
                assessment['critical_issues'].append(f"Low compliance in {area}: {score:.1%}")
        
        # Overall assessment
        avg_score = np.mean(list(assessment['compliance_scores'].values()))
        
        if avg_score >= 0.8:
            assessment['overall_compliance'] = 'compliant'
        elif avg_score >= 0.6:
            assessment['overall_compliance'] = 'partially_compliant'
        else:
            assessment['overall_compliance'] = 'non_compliant'
        
        # Generate recommendations
        assessment['recommendations'] = self._generate_compliance_recommendations(assessment)
        
        return assessment
    
    def _assess_compliance_area(self, area: str, project_details: Dict[str, Any]) -> float:
        """Assess compliance for a specific area."""
        # This is a simplified assessment - in practice, this would involve
        # more sophisticated analysis of project details
        
        if area == 'gdpr_compliance':
            # Check for GDPR-related features
            score = 0.0
            if project_details.get('data_anonymization', False):
                score += 0.3
            if project_details.get('consent_mechanism', False):
                score += 0.3
            if project_details.get('deletion_capability', False):
                score += 0.2
            if project_details.get('privacy_documentation', False):
                score += 0.2
            return score
        
        elif area == 'research_ethics':
            score = 0.0
            if project_details.get('irb_approved', False):
                score += 0.4
            if project_details.get('informed_consent', False):
                score += 0.3
            if project_details.get('risk_assessed', False):
                score += 0.3
            return score
        
        elif area == 'algorithmic_accountability':
            score = 0.0
            if project_details.get('bias_testing', False):
                score += 0.3
            if project_details.get('fairness_metrics', False):
                score += 0.3
            if project_details.get('transparency_docs', False):
                score += 0.2
            if project_details.get('audit_trail', False):
                score += 0.2
            return score
        
        return 0.5  # Default neutral score
    
    def _generate_compliance_recommendations(self, assessment: Dict[str, Any]) -> List[str]:
        """Generate recommendations based on compliance assessment."""
        recommendations = []
        
        for area, score in assessment['compliance_scores'].items():
            if score < 0.7:
                if area == 'gdpr_compliance':
                    recommendations.append("Implement comprehensive data anonymization procedures")
                    recommendations.append("Establish clear consent management system")
                    recommendations.append("Add data deletion capabilities")
                
                elif area == 'research_ethics':
                    recommendations.append("Obtain IRB approval for human subjects research")
                    recommendations.append("Implement informed consent procedures")
                    recommendations.append("Conduct comprehensive risk assessment")
                
                elif area == 'algorithmic_accountability':
                    recommendations.append("Implement systematic bias testing framework")
                    recommendations.append("Add fairness metrics to evaluation pipeline")
                    recommendations.append("Create comprehensive transparency documentation")
        
        return recommendations


def create_privacy_ethics_pipeline(anonymization_level: str = 'standard') -> Tuple[DataAnonymizer, BiasDetector, EthicsFramework]:
    """
    Create complete privacy and ethics pipeline.
    
    Args:
        anonymization_level: Level of data anonymization
        
    Returns:
        Tuple of (anonymizer, bias_detector, ethics_framework)
    """
    anonymizer = DataAnonymizer(anonymization_level=anonymization_level)
    bias_detector = BiasDetector()
    ethics_framework = EthicsFramework()
    
    logger.info(f"Privacy and ethics pipeline created with {anonymization_level} anonymization")
    
    return anonymizer, bias_detector, ethics_framework


if __name__ == "__main__":
    # Example usage
    logger.info("Privacy and ethics framework loaded successfully")
    
    # Test anonymization
    sample_texts = [
        "Contact Dr. John Smith at john.smith@university.edu for dataset access.",
        "The data is available at https://example.com/dataset with DOI: 10.1234/example.2023",
        "Phone: +1-555-123-4567 for questions about the research."
    ]
    
    anonymizer = DataAnonymizer(anonymization_level='standard')
    anonymizer.fit(sample_texts)
    anonymized = anonymizer.transform(sample_texts)
    
    print("Anonymization test completed:")
    for orig, anon in zip(sample_texts, anonymized):
        print(f"Original: {orig}")
        print(f"Anonymized: {anon}")
        print()
