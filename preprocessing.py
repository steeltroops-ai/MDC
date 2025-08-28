"""
Data Preprocessing Module for Make Data Count ML Project

This module provides comprehensive data preprocessing functionality including
PDF/XML text extraction, feature engineering, and data cleaning operations.

Author: ML Enhancement Team
Date: 2024
"""

import re
import sys
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
import warnings

import pandas as pd
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from config import get_config
from utils import timer, safe_execute, ProgressTracker

# Configure logging
logger = logging.getLogger(__name__)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=UserWarning)


class AdvancedPDFExtractor:
    """Production-grade PDF text extraction with multiple fallback strategies."""
    
    def __init__(self):
        self.extraction_methods = [
            ('pdfminer', self._extract_with_pdfminer),
            ('pypdf2', self._extract_with_pypdf2),
            ('pymupdf', self._extract_with_pymupdf),
            ('text_fallback', self._extract_text_fallback)
        ]
        self.quality_threshold = get_config().processing.quality_threshold
        
    @timer
    def extract_with_fallback(self, pdf_path: Path) -> Dict[str, Any]:
        """
        Extract text using multiple fallback methods.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Dictionary with extraction results and metadata
        """
        result = {
            'text': '',
            'pages': [],
            'metadata': {},
            'extraction_method': None,
            'extraction_success': False,
            'quality_score': 0,
            'errors': []
        }
        
        if not pdf_path.exists():
            result['errors'].append(f"PDF file not found: {pdf_path}")
            return result
        
        # Try each extraction method
        for method_name, method_func in self.extraction_methods:
            try:
                logger.debug(f"Trying {method_name} for {pdf_path.name}")
                text = method_func(pdf_path)
                
                if text and len(text.strip()) >= self.quality_threshold:
                    result.update({
                        'text': text,
                        'extraction_method': method_name,
                        'extraction_success': True,
                        'quality_score': len(text.strip())
                    })
                    logger.debug(f"✅ {method_name} succeeded for {pdf_path.name}")
                    break
                else:
                    result['errors'].append(f"{method_name}: Insufficient text extracted")
                    
            except Exception as e:
                error_msg = f"{method_name}: {str(e)}"
                result['errors'].append(error_msg)
                logger.debug(f"❌ {method_name} failed for {pdf_path.name}: {str(e)}")
        
        return result
    
    def _extract_with_pdfminer(self, pdf_path: Path) -> str:
        """Extract text using PDFMiner."""
        try:
            from pdfminer.high_level import extract_text
            return extract_text(str(pdf_path))
        except ImportError:
            raise ImportError("pdfminer.six not available")
    
    def _extract_with_pypdf2(self, pdf_path: Path) -> str:
        """Extract text using PyPDF2."""
        try:
            import PyPDF2
            text = ""
            with open(pdf_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                for page in reader.pages:
                    text += page.extract_text() + "\n"
            return text
        except ImportError:
            raise ImportError("PyPDF2 not available")
    
    def _extract_with_pymupdf(self, pdf_path: Path) -> str:
        """Extract text using PyMuPDF."""
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(str(pdf_path))
            text = ""
            for page in doc:
                text += page.get_text() + "\n"
            doc.close()
            return text
        except ImportError:
            raise ImportError("PyMuPDF not available")
    
    def _extract_text_fallback(self, pdf_path: Path) -> str:
        """Fallback text extraction method."""
        # Simple fallback - return filename and basic info
        return f"PDF file: {pdf_path.name}\nSize: {pdf_path.stat().st_size} bytes"


class XMLExtractor:
    """XML text extraction with robust error handling."""
    
    def __init__(self):
        self.quality_threshold = get_config().processing.quality_threshold
    
    @timer
    def extract_text(self, xml_path: Path) -> Dict[str, Any]:
        """
        Extract text from XML file.
        
        Args:
            xml_path: Path to XML file
            
        Returns:
            Dictionary with extraction results
        """
        result = {
            'text': '',
            'extraction_success': False,
            'quality_score': 0,
            'errors': []
        }
        
        if not xml_path.exists():
            result['errors'].append(f"XML file not found: {xml_path}")
            return result
        
        try:
            # Try different XML parsing approaches
            text = self._extract_with_lxml(xml_path)
            if not text:
                text = self._extract_with_builtin(xml_path)
            
            if text and len(text.strip()) >= self.quality_threshold:
                result.update({
                    'text': text,
                    'extraction_success': True,
                    'quality_score': len(text.strip())
                })
            else:
                result['errors'].append("Insufficient text extracted from XML")
                
        except Exception as e:
            result['errors'].append(f"XML extraction error: {str(e)}")
            logger.warning(f"XML extraction failed for {xml_path}: {str(e)}")
        
        return result
    
    def _extract_with_lxml(self, xml_path: Path) -> str:
        """Extract text using lxml."""
        try:
            from lxml import etree
            with open(xml_path, 'r', encoding='utf-8') as f:
                tree = etree.parse(f)
                return etree.tostring(tree, method='text', encoding='unicode')
        except ImportError:
            raise ImportError("lxml not available")
    
    def _extract_with_builtin(self, xml_path: Path) -> str:
        """Extract text using built-in XML parser."""
        import xml.etree.ElementTree as ET
        tree = ET.parse(xml_path)
        root = tree.getroot()
        return ''.join(root.itertext())


class TextCleaner(BaseEstimator, TransformerMixin):
    """Text cleaning transformer for preprocessing pipeline."""
    
    def __init__(self, 
                 remove_special_chars: bool = True,
                 normalize_whitespace: bool = True,
                 convert_to_lowercase: bool = False,
                 remove_urls: bool = False,
                 remove_emails: bool = False,
                 min_length: int = 10):
        self.remove_special_chars = remove_special_chars
        self.normalize_whitespace = normalize_whitespace
        self.convert_to_lowercase = convert_to_lowercase
        self.remove_urls = remove_urls
        self.remove_emails = remove_emails
        self.min_length = min_length
    
    def fit(self, X, y=None):
        """Fit the transformer (no-op for text cleaning)."""
        return self
    
    def transform(self, X: List[str]) -> List[str]:
        """
        Transform text data by applying cleaning operations.
        
        Args:
            X: List of text strings
            
        Returns:
            List of cleaned text strings
        """
        cleaned_texts = []
        
        for text in X:
            if not isinstance(text, str):
                text = str(text) if text is not None else ""
            
            # Apply cleaning operations
            cleaned_text = self._clean_text(text)
            
            # Filter by minimum length
            if len(cleaned_text.strip()) >= self.min_length:
                cleaned_texts.append(cleaned_text)
            else:
                cleaned_texts.append("")  # Keep empty string to maintain indices
        
        return cleaned_texts
    
    def _clean_text(self, text: str) -> str:
        """Apply all cleaning operations to text."""
        if not text:
            return ""
        
        # Remove URLs if requested
        if self.remove_urls:
            text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove emails if requested
        if self.remove_emails:
            text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '', text)
        
        # Remove special characters if requested (but preserve scientific notation)
        if self.remove_special_chars:
            # Keep alphanumeric, spaces, dots, hyphens, and common scientific symbols
            text = re.sub(r'[^\w\s\.\-\+\(\)\[\]\/\:]+', ' ', text)
        
        # Normalize whitespace
        if self.normalize_whitespace:
            text = re.sub(r'\s+', ' ', text).strip()
        
        # Convert to lowercase if requested
        if self.convert_to_lowercase:
            text = text.lower()
        
        return text


class FeatureExtractor(BaseEstimator, TransformerMixin):
    """Advanced feature extraction with TF-IDF and additional features."""
    
    def __init__(self):
        config = get_config()
        
        # Initialize TF-IDF vectorizers
        self.word_vectorizer = TfidfVectorizer(**config.model.tfidf_word_params)
        self.char_vectorizer = TfidfVectorizer(**config.model.tfidf_char_params)
        
        self.fitted = False
    
    def fit(self, X: List[str], y=None):
        """
        Fit the feature extractors.
        
        Args:
            X: List of text strings
            y: Target labels (unused)
            
        Returns:
            Self
        """
        logger.info("Fitting feature extractors...")
        
        # Clean empty texts
        clean_texts = [text if text and len(text.strip()) > 0 else "empty_text" for text in X]
        
        try:
            # Fit word-level TF-IDF
            self.word_vectorizer.fit(clean_texts)
            logger.info(f"Word vectorizer vocabulary size: {len(self.word_vectorizer.vocabulary_)}")
            
            # Fit character-level TF-IDF
            self.char_vectorizer.fit(clean_texts)
            logger.info(f"Character vectorizer vocabulary size: {len(self.char_vectorizer.vocabulary_)}")
            
            self.fitted = True
            
        except ValueError as e:
            if "empty vocabulary" in str(e):
                logger.warning("Empty vocabulary detected, using fallback feature extraction")
                self._setup_fallback_extractors(clean_texts)
            else:
                raise e
        
        return self
    
    def transform(self, X: List[str]) -> csr_matrix:
        """
        Transform text data to feature matrix.
        
        Args:
            X: List of text strings
            
        Returns:
            Sparse feature matrix
        """
        if not self.fitted:
            raise ValueError("FeatureExtractor must be fitted before transform")
        
        # Clean empty texts
        clean_texts = [text if text and len(text.strip()) > 0 else "empty_text" for text in X]
        
        features = []
        
        try:
            # Extract word-level features
            word_features = self.word_vectorizer.transform(clean_texts)
            features.append(word_features)
            logger.debug(f"Word features shape: {word_features.shape}")
            
            # Extract character-level features
            char_features = self.char_vectorizer.transform(clean_texts)
            features.append(char_features)
            logger.debug(f"Character features shape: {char_features.shape}")
            
        except Exception as e:
            logger.warning(f"Feature extraction error: {str(e)}, using fallback")
            return self._fallback_features(clean_texts)
        
        # Combine features
        if features:
            combined_features = hstack(features)
            logger.info(f"Combined features shape: {combined_features.shape}")
            return combined_features
        else:
            return self._fallback_features(clean_texts)
    
    def _setup_fallback_extractors(self, texts: List[str]):
        """Setup fallback feature extractors for edge cases."""
        # Create simple count vectorizer as fallback
        self.word_vectorizer = CountVectorizer(
            max_features=1000,
            ngram_range=(1, 1),
            min_df=1,
            token_pattern=r'\b\w+\b'
        )
        self.word_vectorizer.fit(texts)
        
        self.char_vectorizer = CountVectorizer(
            max_features=500,
            analyzer='char',
            ngram_range=(2, 3),
            min_df=1
        )
        self.char_vectorizer.fit(texts)
    
    def _fallback_features(self, texts: List[str]) -> csr_matrix:
        """Create basic fallback features."""
        logger.warning("Using basic fallback features")
        
        # Create simple features: text length, word count, etc.
        features = []
        for text in texts:
            text_features = [
                len(text),
                len(text.split()),
                text.count('doi'),
                text.count('http'),
                text.count('@'),
                1 if 'dataset' in text.lower() else 0
            ]
            features.append(text_features)
        
        return csr_matrix(np.array(features))


class DataProcessor:
    """Main data processing pipeline coordinator."""
    
    def __init__(self):
        self.config = get_config()
        self.pdf_extractor = AdvancedPDFExtractor()
        self.xml_extractor = XMLExtractor()
        self.text_cleaner = TextCleaner(
            remove_special_chars=self.config.processing.remove_special_chars,
            normalize_whitespace=self.config.processing.normalize_whitespace,
            convert_to_lowercase=self.config.processing.convert_to_lowercase,
            remove_urls=self.config.processing.remove_urls,
            remove_emails=self.config.processing.remove_emails
        )
        self.feature_extractor = FeatureExtractor()
    
    @timer
    def process_articles(self, article_ids: List[str]) -> Tuple[pd.DataFrame, csr_matrix]:
        """
        Process articles and extract features.
        
        Args:
            article_ids: List of article identifiers
            
        Returns:
            Tuple of (metadata_df, feature_matrix)
        """
        logger.info(f"Processing {len(article_ids)} articles...")
        
        # Extract text from all articles
        texts = []
        metadata = []
        
        progress = ProgressTracker(len(article_ids), "Extracting text")
        
        for article_id in article_ids:
            text, meta = self._extract_article_text(article_id)
            texts.append(text)
            metadata.append({
                'article_id': article_id,
                'text_length': len(text),
                'extraction_success': meta.get('extraction_success', False),
                'extraction_method': meta.get('extraction_method', 'unknown')
            })
            progress.update()
        
        # Create metadata DataFrame
        metadata_df = pd.DataFrame(metadata)
        
        # Clean texts
        logger.info("Cleaning text data...")
        cleaned_texts = self.text_cleaner.fit_transform(texts)
        
        # Extract features
        logger.info("Extracting features...")
        feature_matrix = self.feature_extractor.fit_transform(cleaned_texts)
        
        logger.info(f"Processing complete. Feature matrix shape: {feature_matrix.shape}")
        
        return metadata_df, feature_matrix
    
    def _extract_article_text(self, article_id: str) -> Tuple[str, Dict[str, Any]]:
        """
        Extract text from a single article (XML or PDF).
        
        Args:
            article_id: Article identifier
            
        Returns:
            Tuple of (extracted_text, metadata)
        """
        # Try XML first
        xml_path = self.config.data.train_xml_dir / f"{article_id}.xml"
        if xml_path.exists():
            result = self.xml_extractor.extract_text(xml_path)
            if result['extraction_success']:
                return result['text'], result
        
        # Try PDF as fallback
        pdf_path = self.config.data.train_pdf_dir / f"{article_id}.pdf"
        if pdf_path.exists():
            result = self.pdf_extractor.extract_with_fallback(pdf_path)
            if result['extraction_success']:
                return result['text'], result
        
        # Return empty text if no file found
        logger.warning(f"No XML or PDF found for article: {article_id}")
        return "", {'extraction_success': False, 'extraction_method': 'none'}
    
    def create_preprocessing_pipeline(self) -> Pipeline:
        """
        Create sklearn preprocessing pipeline.
        
        Returns:
            Configured preprocessing pipeline
        """
        pipeline = Pipeline([
            ('text_cleaner', self.text_cleaner),
            ('feature_extractor', self.feature_extractor)
        ])
        
        return pipeline


def load_and_preprocess_data() -> Tuple[pd.DataFrame, csr_matrix, pd.Series]:
    """
    Load and preprocess the complete dataset.
    
    Returns:
        Tuple of (metadata_df, feature_matrix, labels)
    """
    config = get_config()
    
    # Load labels
    labels_df = pd.read_csv(config.data.input_root / config.data.train_labels_file)
    logger.info(f"Loaded {len(labels_df)} training samples")
    
    # Get unique article IDs
    article_ids = labels_df['article_id'].unique().tolist()
    logger.info(f"Found {len(article_ids)} unique articles")
    
    # Process articles
    processor = DataProcessor()
    metadata_df, feature_matrix = processor.process_articles(article_ids)
    
    # Merge with labels
    full_df = labels_df.merge(metadata_df, on='article_id', how='left')
    
    # Extract labels
    labels = full_df['type']
    
    return full_df, feature_matrix, labels
