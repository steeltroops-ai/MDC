"""
Model Definitions and Training Module for Make Data Count ML Project

This module provides model architectures, training procedures, and ensemble methods
including SciBERT multi-task models and classical ML approaches.

Author: ML Enhancement Team
Date: 2024
"""

import logging
from typing import Dict, List, Optional, Tuple, Any, Union
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy.sparse import csr_matrix

# Scikit-learn models
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import cross_val_score
import joblib

# Transformers
try:
    from transformers import (
        AutoTokenizer, AutoModel, AutoModelForSequenceClassification,
        AutoModelForTokenClassification, TrainingArguments, Trainer
    )
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    warnings.warn("Transformers library not available. SciBERT functionality will be limited.")

# XGBoost
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    warnings.warn("XGBoost not available. Using RandomForest instead.")

from config import get_config
from utils import timer, safe_execute

# Configure logging
logger = logging.getLogger(__name__)


class MultiTaskDatasetExtractor(nn.Module):
    """Multi-task SciBERT model for dataset extraction and classification."""
    
    def __init__(self, base_model_name: str, num_classification_labels: int = 2, 
                 num_span_labels: int = 3):
        super().__init__()
        
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("Transformers library required for SciBERT model")
        
        # Shared transformer backbone
        self.backbone = AutoModel.from_pretrained(base_model_name)
        self.hidden_size = self.backbone.config.hidden_size
        self.dropout = nn.Dropout(0.3)
        
        # Task-specific heads
        self.span_detector = nn.Linear(self.hidden_size, num_span_labels)  # B-I-O tagging
        self.type_classifier = nn.Linear(self.hidden_size, num_classification_labels)  # Primary/Secondary
        self.confidence_estimator = nn.Linear(self.hidden_size, 1)  # Confidence scoring
        self.section_classifier = nn.Linear(self.hidden_size, 8)  # Section types
        
        # Cross-task attention for enhanced feature sharing
        self.task_attention = nn.MultiheadAttention(
            embed_dim=self.hidden_size,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        
        # Task weights for loss balancing
        self.task_weights = {
            'span_detection': 1.0,
            'classification': 1.0,
            'confidence': 0.5,
            'section': 0.5
        }
    
    def forward(self, input_ids, attention_mask, token_type_ids=None):
        """Forward pass through multi-task model."""
        # Shared backbone processing
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_hidden_states=True
        )
        
        sequence_output = outputs.last_hidden_state  # [batch_size, seq_len, hidden_size]
        pooled_output = outputs.pooler_output  # [batch_size, hidden_size]
        
        # Apply dropout
        sequence_output = self.dropout(sequence_output)
        pooled_output = self.dropout(pooled_output)
        
        # Cross-task attention enhancement
        enhanced_sequence, _ = self.task_attention(
            sequence_output, sequence_output, sequence_output
        )
        enhanced_sequence = enhanced_sequence + sequence_output  # Residual connection
        
        # Task-specific predictions
        span_logits = self.span_detector(enhanced_sequence)
        type_logits = self.type_classifier(pooled_output)
        confidence_scores = torch.sigmoid(self.confidence_estimator(pooled_output))
        section_logits = self.section_classifier(pooled_output)
        
        return {
            'span_logits': span_logits,
            'type_logits': type_logits,
            'confidence_scores': confidence_scores,
            'section_logits': section_logits
        }
    
    def compute_loss(self, outputs, labels):
        """Compute multi-task loss."""
        losses = {}
        total_loss = 0
        
        # Span detection loss (token-level)
        if 'span_labels' in labels:
            span_loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
            span_loss = span_loss_fn(
                outputs['span_logits'].view(-1, outputs['span_logits'].size(-1)),
                labels['span_labels'].view(-1)
            )
            losses['span_detection'] = span_loss
            total_loss += self.task_weights['span_detection'] * span_loss
        
        # Classification loss
        if 'type_labels' in labels:
            type_loss_fn = nn.CrossEntropyLoss()
            type_loss = type_loss_fn(outputs['type_logits'], labels['type_labels'])
            losses['classification'] = type_loss
            total_loss += self.task_weights['classification'] * type_loss
        
        # Confidence loss (regression)
        if 'confidence_labels' in labels:
            confidence_loss_fn = nn.MSELoss()
            confidence_loss = confidence_loss_fn(
                outputs['confidence_scores'].squeeze(),
                labels['confidence_labels'].float()
            )
            losses['confidence'] = confidence_loss
            total_loss += self.task_weights['confidence'] * confidence_loss
        
        # Section classification loss
        if 'section_labels' in labels:
            section_loss_fn = nn.CrossEntropyLoss()
            section_loss = section_loss_fn(outputs['section_logits'], labels['section_labels'])
            losses['section'] = section_loss
            total_loss += self.task_weights['section'] * section_loss
        
        losses['total'] = total_loss
        return losses


class SciBERTClassifier:
    """Wrapper class for SciBERT-based classification."""
    
    def __init__(self, model_name: str = "allenai/scibert_scivocab_uncased", 
                 num_labels: int = 3, max_length: int = 512):
        self.model_name = model_name
        self.num_labels = num_labels
        self.max_length = max_length
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        if TRANSFORMERS_AVAILABLE:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name, num_labels=num_labels
            )
            self.model.to(self.device)
        else:
            logger.warning("Transformers not available. SciBERT functionality disabled.")
            self.tokenizer = None
            self.model = None
    
    @timer
    def fit(self, texts: List[str], labels: List[int], validation_texts: Optional[List[str]] = None,
            validation_labels: Optional[List[int]] = None):
        """Train the SciBERT model."""
        if not TRANSFORMERS_AVAILABLE or self.model is None:
            logger.error("Cannot train SciBERT: Transformers not available")
            return self
        
        config = get_config()
        
        # Tokenize texts
        train_encodings = self.tokenizer(
            texts, truncation=True, padding=True, max_length=self.max_length,
            return_tensors='pt'
        )
        
        # Create dataset
        train_dataset = SciBERTDataset(train_encodings, labels)
        
        val_dataset = None
        if validation_texts and validation_labels:
            val_encodings = self.tokenizer(
                validation_texts, truncation=True, padding=True, 
                max_length=self.max_length, return_tensors='pt'
            )
            val_dataset = SciBERTDataset(val_encodings, validation_labels)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir='./results',
            num_train_epochs=config.model.num_epochs,
            per_device_train_batch_size=config.model.batch_size,
            per_device_eval_batch_size=config.model.batch_size,
            warmup_steps=config.model.warmup_steps,
            weight_decay=config.model.weight_decay,
            logging_dir='./logs',
            logging_steps=100,
            evaluation_strategy="epoch" if val_dataset else "no",
            save_strategy="epoch",
            load_best_model_at_end=True if val_dataset else False,
            learning_rate=config.model.learning_rate,
            fp16=torch.cuda.is_available(),
        )
        
        # Create trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
        )
        
        # Train model
        trainer.train()
        
        return self
    
    def predict(self, texts: List[str]) -> np.ndarray:
        """Make predictions on texts."""
        if not TRANSFORMERS_AVAILABLE or self.model is None:
            logger.error("Cannot predict: SciBERT not available")
            return np.zeros(len(texts))
        
        self.model.eval()
        predictions = []
        
        with torch.no_grad():
            for text in texts:
                encoding = self.tokenizer(
                    text, truncation=True, padding=True, max_length=self.max_length,
                    return_tensors='pt'
                ).to(self.device)
                
                outputs = self.model(**encoding)
                prediction = torch.argmax(outputs.logits, dim=-1).cpu().numpy()[0]
                predictions.append(prediction)
        
        return np.array(predictions)
    
    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """Get prediction probabilities."""
        if not TRANSFORMERS_AVAILABLE or self.model is None:
            logger.error("Cannot predict probabilities: SciBERT not available")
            return np.zeros((len(texts), self.num_labels))
        
        self.model.eval()
        probabilities = []
        
        with torch.no_grad():
            for text in texts:
                encoding = self.tokenizer(
                    text, truncation=True, padding=True, max_length=self.max_length,
                    return_tensors='pt'
                ).to(self.device)
                
                outputs = self.model(**encoding)
                probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
                probabilities.append(probs)
        
        return np.array(probabilities)


class SciBERTDataset(Dataset):
    """Dataset class for SciBERT training."""
    
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    
    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item
    
    def __len__(self):
        return len(self.labels)


class EnsembleClassifier(BaseEstimator, ClassifierMixin):
    """Advanced ensemble classifier with multiple base models."""
    
    def __init__(self, use_scibert: bool = True, use_xgboost: bool = True):
        self.use_scibert = use_scibert and TRANSFORMERS_AVAILABLE
        self.use_xgboost = use_xgboost and XGBOOST_AVAILABLE
        self.models = {}
        self.ensemble = None
        self.fitted = False
        
        config = get_config()
        self.config = config
    
    def _initialize_models(self):
        """Initialize base models for ensemble."""
        models = []
        
        # Random Forest
        rf_model = RandomForestClassifier(**self.config.model.random_forest_params)
        models.append(('random_forest', rf_model))
        self.models['random_forest'] = rf_model
        
        # XGBoost (if available)
        if self.use_xgboost:
            xgb_model = xgb.XGBClassifier(**self.config.model.xgboost_params)
            models.append(('xgboost', xgb_model))
            self.models['xgboost'] = xgb_model
        
        # Logistic Regression
        lr_model = LogisticRegression(**self.config.model.logistic_regression_params)
        models.append(('logistic_regression', lr_model))
        self.models['logistic_regression'] = lr_model
        
        # Create voting ensemble
        self.ensemble = VotingClassifier(
            estimators=models,
            voting='soft',  # Use probability averaging
            n_jobs=-1
        )
        
        logger.info(f"Initialized ensemble with {len(models)} base models")
    
    @timer
    def fit(self, X: Union[np.ndarray, csr_matrix], y: np.ndarray):
        """Fit the ensemble model."""
        self._initialize_models()
        
        logger.info(f"Training ensemble on {X.shape[0]} samples with {X.shape[1]} features")
        
        # Fit ensemble
        self.ensemble.fit(X, y)
        
        # Log individual model performance
        self._log_individual_performance(X, y)
        
        self.fitted = True
        return self
    
    def predict(self, X: Union[np.ndarray, csr_matrix]) -> np.ndarray:
        """Make predictions using ensemble."""
        if not self.fitted:
            raise ValueError("Ensemble must be fitted before prediction")
        
        return self.ensemble.predict(X)
    
    def predict_proba(self, X: Union[np.ndarray, csr_matrix]) -> np.ndarray:
        """Get prediction probabilities from ensemble."""
        if not self.fitted:
            raise ValueError("Ensemble must be fitted before prediction")
        
        return self.ensemble.predict_proba(X)
    
    def _log_individual_performance(self, X, y):
        """Log performance of individual models."""
        logger.info("Individual model cross-validation scores:")
        
        for name, model in self.models.items():
            try:
                scores = cross_val_score(model, X, y, cv=3, scoring='f1_weighted', n_jobs=-1)
                logger.info(f"  {name}: {scores.mean():.4f} ± {scores.std():.4f}")
            except Exception as e:
                logger.warning(f"  {name}: Error computing CV score - {str(e)}")
    
    def get_feature_importance(self) -> Dict[str, np.ndarray]:
        """Get feature importance from tree-based models."""
        importance_dict = {}
        
        for name, model in self.models.items():
            if hasattr(model, 'feature_importances_'):
                importance_dict[name] = model.feature_importances_
        
        return importance_dict
    
    def save_model(self, filepath: str):
        """Save the trained ensemble model."""
        if not self.fitted:
            raise ValueError("Cannot save unfitted model")
        
        joblib.dump(self.ensemble, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load a trained ensemble model."""
        self.ensemble = joblib.load(filepath)
        self.fitted = True
        logger.info(f"Model loaded from {filepath}")


class BaselineModels:
    """Collection of baseline models for comparison."""
    
    @staticmethod
    def most_frequent_baseline(y_train: np.ndarray) -> BaseEstimator:
        """Most frequent class baseline."""
        from sklearn.dummy import DummyClassifier
        return DummyClassifier(strategy='most_frequent')
    
    @staticmethod
    def random_baseline(y_train: np.ndarray) -> BaseEstimator:
        """Random prediction baseline with class priors."""
        from sklearn.dummy import DummyClassifier
        return DummyClassifier(strategy='stratified', random_state=42)
    
    @staticmethod
    def simple_heuristic_baseline() -> BaseEstimator:
        """Simple heuristic-based baseline."""
        return SimpleHeuristicClassifier()


class SimpleHeuristicClassifier(BaseEstimator, ClassifierMixin):
    """Simple heuristic classifier based on text patterns."""
    
    def __init__(self):
        self.classes_ = None
        self.fitted = False
    
    def fit(self, X, y):
        """Fit the heuristic classifier."""
        self.classes_ = np.unique(y)
        self.fitted = True
        return self
    
    def predict(self, X):
        """Make predictions based on simple heuristics."""
        if not self.fitted:
            raise ValueError("Classifier must be fitted before prediction")
        
        predictions = []
        
        for text in X:
            if isinstance(text, str):
                # Simple heuristics based on text content
                if 'doi' in text.lower() or 'dataset' in text.lower():
                    pred = 'Primary'  # Assume primary if DOI or dataset mentioned
                elif 'http' in text.lower():
                    pred = 'Secondary'  # Assume secondary if URL present
                else:
                    pred = 'Missing'  # Default to missing
            else:
                pred = 'Missing'  # Default for non-text input
            
            predictions.append(pred)
        
        return np.array(predictions)
    
    def predict_proba(self, X):
        """Return dummy probabilities."""
        predictions = self.predict(X)
        n_samples = len(predictions)
        n_classes = len(self.classes_)
        
        # Create dummy probabilities
        probas = np.zeros((n_samples, n_classes))
        for i, pred in enumerate(predictions):
            class_idx = np.where(self.classes_ == pred)[0][0]
            probas[i, class_idx] = 1.0
        
        return probas


def create_model_pipeline(model_type: str = 'ensemble') -> BaseEstimator:
    """
    Create a model pipeline based on specified type.
    
    Args:
        model_type: Type of model ('ensemble', 'scibert', 'baseline')
        
    Returns:
        Configured model pipeline
    """
    if model_type == 'ensemble':
        return EnsembleClassifier()
    elif model_type == 'scibert':
        return SciBERTClassifier()
    elif model_type == 'baseline':
        return BaselineModels.most_frequent_baseline(None)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


# Model registry for easy access
MODEL_REGISTRY = {
    'ensemble': EnsembleClassifier,
    'scibert': SciBERTClassifier,
    'random_forest': lambda: RandomForestClassifier(**get_config().model.random_forest_params),
    'logistic_regression': lambda: LogisticRegression(**get_config().model.logistic_regression_params),
    'baseline_frequent': BaselineModels.most_frequent_baseline,
    'baseline_random': BaselineModels.random_baseline,
    'baseline_heuristic': BaselineModels.simple_heuristic_baseline
}
