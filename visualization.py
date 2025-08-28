"""
Visualization Module for Make Data Count ML Project

This module provides publication-quality visualization functions for model analysis,
performance evaluation, and results presentation.

Author: ML Enhancement Team
Date: 2024
"""

import logging
from typing import Dict, List, Optional, Tuple, Any, Union
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

from config import get_config
from utils import timer, safe_execute

# Configure logging
logger = logging.getLogger(__name__)

# Set publication-quality style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# Publication settings
PUBLICATION_CONFIG = {
    'figure.figsize': (10, 6),
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'grid.alpha': 0.3
}

# Apply publication settings
plt.rcParams.update(PUBLICATION_CONFIG)


class PublicationPlotter:
    """Publication-quality plotting framework."""
    
    def __init__(self, style: str = 'publication'):
        self.style = style
        self.color_palette = sns.color_palette("husl", 8)
        self.setup_style()
    
    def setup_style(self):
        """Setup plotting style."""
        if self.style == 'publication':
            plt.rcParams.update(PUBLICATION_CONFIG)
        
        # Set color palette
        sns.set_palette(self.color_palette)
    
    @timer
    def plot_confusion_matrix(self, cm: np.ndarray, class_names: List[str], 
                             normalize: bool = True, title: str = "Confusion Matrix",
                             save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot publication-quality confusion matrix.
        
        Args:
            cm: Confusion matrix
            class_names: Class names
            normalize: Whether to normalize the matrix
            title: Plot title
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(8, 6))
        
        if normalize:
            cm_plot = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
            cbar_label = 'Normalized Frequency'
        else:
            cm_plot = cm
            fmt = 'd'
            cbar_label = 'Count'
        
        # Create heatmap
        im = ax.imshow(cm_plot, interpolation='nearest', cmap='Blues')
        
        # Add colorbar
        cbar = ax.figure.colorbar(im, ax=ax)
        cbar.ax.set_ylabel(cbar_label, rotation=-90, va="bottom")
        
        # Set ticks and labels
        ax.set(xticks=np.arange(cm.shape[1]),
               yticks=np.arange(cm.shape[0]),
               xticklabels=class_names,
               yticklabels=class_names,
               title=title,
               ylabel='True Label',
               xlabel='Predicted Label')
        
        # Rotate the tick labels and set their alignment
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        
        # Add text annotations
        thresh = cm_plot.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm_plot[i, j], fmt),
                       ha="center", va="center",
                       color="white" if cm_plot[i, j] > thresh else "black")
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {save_path}")
        
        return fig
    
    @timer
    def plot_classification_report(self, report_dict: Dict[str, Any], 
                                  title: str = "Classification Report",
                                  save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot classification report as heatmap.
        
        Args:
            report_dict: Classification report dictionary
            title: Plot title
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        # Extract metrics for each class
        classes = [key for key in report_dict.keys() 
                  if key not in ['accuracy', 'macro avg', 'weighted avg']]
        
        metrics = ['precision', 'recall', 'f1-score']
        data = []
        
        for cls in classes:
            if isinstance(report_dict[cls], dict):
                row = [report_dict[cls].get(metric, 0) for metric in metrics]
                data.append(row)
        
        if not data:
            logger.warning("No class data found in classification report")
            return plt.figure()
        
        # Create DataFrame
        df = pd.DataFrame(data, index=classes, columns=metrics)
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(df, annot=True, cmap='RdYlBu_r', center=0.5, 
                   square=True, ax=ax, cbar_kws={'label': 'Score'})
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Metrics', fontsize=12)
        ax.set_ylabel('Classes', fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Classification report saved to {save_path}")
        
        return fig
    
    @timer
    def plot_model_comparison(self, results: Dict[str, Dict[str, float]], 
                             metric: str = 'f1_weighted',
                             title: str = "Model Performance Comparison",
                             save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot model comparison with error bars.
        
        Args:
            results: Dictionary of model results
            metric: Metric to compare
            title: Plot title
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        models = list(results.keys())
        means = [results[model].get(f'{metric}_mean', 0) for model in models]
        stds = [results[model].get(f'{metric}_std', 0) for model in models]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Create bar plot with error bars
        bars = ax.bar(models, means, yerr=stds, capsize=5, 
                     color=self.color_palette[:len(models)], alpha=0.8)
        
        # Add value labels on bars
        for bar, mean, std in zip(bars, means, stds):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + std + 0.01,
                   f'{mean:.3f}±{std:.3f}', ha='center', va='bottom', fontsize=10)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_ylabel(f'{metric.replace("_", " ").title()}', fontsize=12)
        ax.set_xlabel('Models', fontsize=12)
        
        # Rotate x-axis labels if needed
        if len(max(models, key=len)) > 10:
            plt.xticks(rotation=45, ha='right')
        
        # Add grid
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Model comparison saved to {save_path}")
        
        return fig
    
    @timer
    def plot_learning_curves(self, train_scores: np.ndarray, val_scores: np.ndarray,
                            train_sizes: np.ndarray, title: str = "Learning Curves",
                            save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot learning curves with confidence intervals.
        
        Args:
            train_scores: Training scores
            val_scores: Validation scores
            train_sizes: Training set sizes
            title: Plot title
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Calculate means and standard deviations
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        # Plot learning curves
        ax.plot(train_sizes, train_mean, 'o-', color='blue', label='Training Score')
        ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, 
                       alpha=0.2, color='blue')
        
        ax.plot(train_sizes, val_mean, 'o-', color='red', label='Validation Score')
        ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, 
                       alpha=0.2, color='red')
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Training Set Size', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Learning curves saved to {save_path}")
        
        return fig
    
    @timer
    def plot_feature_importance(self, importance_scores: np.ndarray, 
                               feature_names: Optional[List[str]] = None,
                               top_k: int = 20, title: str = "Feature Importance",
                               save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot feature importance scores.
        
        Args:
            importance_scores: Feature importance scores
            feature_names: Feature names
            top_k: Number of top features to show
            title: Plot title
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(len(importance_scores))]
        
        # Sort features by importance
        indices = np.argsort(importance_scores)[::-1][:top_k]
        top_scores = importance_scores[indices]
        top_names = [feature_names[i] for i in indices]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Create horizontal bar plot
        bars = ax.barh(range(len(top_scores)), top_scores, 
                      color=self.color_palette[0], alpha=0.8)
        
        ax.set_yticks(range(len(top_scores)))
        ax.set_yticklabels(top_names)
        ax.set_xlabel('Importance Score', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        # Add value labels
        for i, (bar, score) in enumerate(zip(bars, top_scores)):
            ax.text(score + 0.001, bar.get_y() + bar.get_height()/2,
                   f'{score:.3f}', va='center', fontsize=9)
        
        # Invert y-axis to show highest importance at top
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Feature importance saved to {save_path}")
        
        return fig
    
    @timer
    def plot_class_distribution(self, y: np.ndarray, class_names: Optional[List[str]] = None,
                               title: str = "Class Distribution",
                               save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot class distribution with statistics.
        
        Args:
            y: Labels array
            class_names: Class names
            title: Plot title
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        # Count classes
        unique, counts = np.unique(y, return_counts=True)
        
        if class_names is None:
            class_names = [str(cls) for cls in unique]
        
        # Calculate percentages
        percentages = counts / len(y) * 100
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Bar plot
        bars = ax1.bar(class_names, counts, color=self.color_palette[:len(unique)], alpha=0.8)
        ax1.set_title('Class Counts', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Count', fontsize=10)
        ax1.set_xlabel('Classes', fontsize=10)
        
        # Add count labels
        for bar, count in zip(bars, counts):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    str(count), ha='center', va='bottom', fontsize=9)
        
        # Pie chart
        ax2.pie(counts, labels=class_names, autopct='%1.1f%%', 
               colors=self.color_palette[:len(unique)], startangle=90)
        ax2.set_title('Class Distribution', fontsize=12, fontweight='bold')
        
        plt.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Class distribution saved to {save_path}")
        
        return fig
    
    @timer
    def plot_validation_curves(self, param_range: np.ndarray, train_scores: np.ndarray,
                              val_scores: np.ndarray, param_name: str,
                              title: str = "Validation Curve",
                              save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot validation curves for hyperparameter tuning.
        
        Args:
            param_range: Parameter values
            train_scores: Training scores
            val_scores: Validation scores
            param_name: Parameter name
            title: Plot title
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Calculate means and standard deviations
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        # Plot validation curves
        ax.semilogx(param_range, train_mean, 'o-', color='blue', label='Training Score')
        ax.fill_between(param_range, train_mean - train_std, train_mean + train_std, 
                       alpha=0.2, color='blue')
        
        ax.semilogx(param_range, val_mean, 'o-', color='red', label='Validation Score')
        ax.fill_between(param_range, val_mean - val_std, val_mean + val_std, 
                       alpha=0.2, color='red')
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel(param_name, fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Validation curves saved to {save_path}")
        
        return fig


class InteractivePlotter:
    """Interactive plotting functionality using Plotly (if available)."""
    
    def __init__(self):
        try:
            import plotly.graph_objects as go
            import plotly.express as px
            self.plotly_available = True
            self.go = go
            self.px = px
        except ImportError:
            self.plotly_available = False
            logger.warning("Plotly not available. Interactive plots disabled.")
    
    def create_interactive_confusion_matrix(self, cm: np.ndarray, class_names: List[str]) -> Any:
        """Create interactive confusion matrix."""
        if not self.plotly_available:
            logger.warning("Plotly not available for interactive plots")
            return None
        
        fig = self.px.imshow(cm, 
                            labels=dict(x="Predicted", y="True", color="Count"),
                            x=class_names, y=class_names,
                            color_continuous_scale='Blues',
                            title="Interactive Confusion Matrix")
        
        # Add text annotations
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                fig.add_annotation(x=j, y=i, text=str(cm[i, j]),
                                 showarrow=False, font=dict(color="white" if cm[i, j] > cm.max()/2 else "black"))
        
        return fig


def create_comprehensive_report(results: Dict[str, Any], output_dir: str = "plots") -> None:
    """
    Create comprehensive visualization report.
    
    Args:
        results: Evaluation results dictionary
        output_dir: Output directory for plots
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    plotter = PublicationPlotter()
    
    # Plot confusion matrix if available
    if 'confusion_matrix' in results:
        cm_data = results['confusion_matrix']
        fig = plotter.plot_confusion_matrix(
            np.array(cm_data['matrix']),
            cm_data['class_names'],
            save_path=f"{output_dir}/confusion_matrix.png"
        )
        plt.close(fig)
    
    # Plot classification report if available
    if 'classification_report' in results:
        fig = plotter.plot_classification_report(
            results['classification_report'],
            save_path=f"{output_dir}/classification_report.png"
        )
        plt.close(fig)
    
    logger.info(f"Comprehensive report saved to {output_dir}")


# Global plotter instance
plotter = PublicationPlotter()
