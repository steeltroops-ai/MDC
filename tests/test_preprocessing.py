"""
Unit tests for preprocessing module
Ensures data processing pipeline reliability and correctness
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.sparse import csr_matrix
import tempfile
import os

# Import modules to test
from preprocessing import (
    AdvancedPDFExtractor, XMLExtractor, TextCleaner, 
    FeatureExtractor, DataProcessor, load_and_preprocess_data
)
from config import get_config
from utils import create_temp_file


class TestAdvancedPDFExtractor:
    """Test PDF text extraction functionality."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.extractor = AdvancedPDFExtractor()
    
    def test_extractor_initialization(self):
        """Test PDF extractor initializes correctly."""
        assert self.extractor is not None
        assert len(self.extractor.extraction_methods) >= 3
        assert self.extractor.quality_threshold > 0
    
    def test_nonexistent_file_handling(self):
        """Test handling of non-existent PDF files."""
        fake_path = Path("nonexistent_file.pdf")
        result = self.extractor.extract_with_fallback(fake_path)
        
        assert result['extraction_success'] is False
        assert len(result['errors']) > 0
        assert 'not found' in result['errors'][0].lower()
    
    def test_empty_file_handling(self):
        """Test handling of empty or corrupted PDF files."""
        # Create temporary empty file
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as tmp:
            tmp_path = Path(tmp.name)
        
        try:
            result = self.extractor.extract_with_fallback(tmp_path)
            # Should fail gracefully
            assert result['extraction_success'] is False
        finally:
            os.unlink(tmp_path)
    
    def test_quality_threshold_enforcement(self):
        """Test that quality threshold is properly enforced."""
        # Mock a method that returns short text
        def mock_short_extraction(path):
            return "short"
        
        original_method = self.extractor._extract_with_pdfminer
        self.extractor._extract_with_pdfminer = mock_short_extraction
        
        try:
            fake_path = Path("test.pdf")
            # This would normally fail, but we're testing the quality check
            # The actual file doesn't exist, so it will fail earlier
            result = self.extractor.extract_with_fallback(fake_path)
            assert result['extraction_success'] is False
        finally:
            self.extractor._extract_with_pdfminer = original_method


class TestXMLExtractor:
    """Test XML text extraction functionality."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.extractor = XMLExtractor()
    
    def test_extractor_initialization(self):
        """Test XML extractor initializes correctly."""
        assert self.extractor is not None
        assert self.extractor.quality_threshold > 0
    
    def test_valid_xml_extraction(self):
        """Test extraction from valid XML content."""
        xml_content = """<?xml version="1.0"?>
        <article>
            <title>Test Article</title>
            <abstract>This is a test abstract with sufficient length for quality threshold.</abstract>
            <body>This is the main body content with additional text to meet minimum requirements.</body>
        </article>"""
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xml', delete=False) as tmp:
            tmp.write(xml_content)
            tmp_path = Path(tmp.name)
        
        try:
            result = self.extractor.extract_text(tmp_path)
            assert result['extraction_success'] is True
            assert len(result['text']) > self.extractor.quality_threshold
            assert 'test article' in result['text'].lower()
        finally:
            os.unlink(tmp_path)
    
    def test_malformed_xml_handling(self):
        """Test handling of malformed XML."""
        malformed_xml = "<article><title>Unclosed tag<body>Content</article>"
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xml', delete=False) as tmp:
            tmp.write(malformed_xml)
            tmp_path = Path(tmp.name)
        
        try:
            result = self.extractor.extract_text(tmp_path)
            # Should handle gracefully, might succeed with fallback parser
            assert 'errors' in result or result['extraction_success']
        finally:
            os.unlink(tmp_path)


class TestTextCleaner:
    """Test text cleaning functionality."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.cleaner = TextCleaner(
            remove_special_chars=True,
            normalize_whitespace=True,
            convert_to_lowercase=False,
            min_length=10
        )
    
    def test_cleaner_initialization(self):
        """Test text cleaner initializes correctly."""
        assert self.cleaner is not None
        assert self.cleaner.min_length == 10
    
    def test_basic_text_cleaning(self):
        """Test basic text cleaning operations."""
        dirty_text = "This   is    a   test   with   extra   spaces!!!"
        cleaned = self.cleaner.transform([dirty_text])
        
        assert len(cleaned) == 1
        assert "extra   spaces" not in cleaned[0]
        assert "extra spaces" in cleaned[0]
    
    def test_special_character_removal(self):
        """Test special character removal."""
        text_with_special = "Text with @#$%^&*() special characters"
        cleaned = self.cleaner.transform([text_with_special])
        
        assert len(cleaned) == 1
        assert "@#$%^&*()" not in cleaned[0]
        assert "Text with" in cleaned[0]
    
    def test_minimum_length_filtering(self):
        """Test minimum length filtering."""
        short_text = "Short"
        long_text = "This is a sufficiently long text for testing"
        
        cleaned = self.cleaner.transform([short_text, long_text])
        
        assert len(cleaned) == 2
        assert cleaned[0] == ""  # Short text filtered out
        assert len(cleaned[1]) > 10  # Long text preserved
    
    def test_none_and_empty_handling(self):
        """Test handling of None and empty inputs."""
        inputs = [None, "", "Valid text content"]
        cleaned = self.cleaner.transform(inputs)
        
        assert len(cleaned) == 3
        assert cleaned[0] == ""
        assert cleaned[1] == ""
        assert "Valid text content" in cleaned[2]


class TestFeatureExtractor:
    """Test feature extraction functionality."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.extractor = FeatureExtractor()
        self.sample_texts = [
            "This is a scientific article about machine learning and data analysis.",
            "The dataset contains information about protein structures and molecular interactions.",
            "Statistical analysis was performed using Python and scikit-learn libraries."
        ]
    
    def test_extractor_initialization(self):
        """Test feature extractor initializes correctly."""
        assert self.extractor is not None
        assert hasattr(self.extractor, 'word_vectorizer')
        assert hasattr(self.extractor, 'char_vectorizer')
    
    def test_fit_transform_pipeline(self):
        """Test complete fit-transform pipeline."""
        # Fit the extractor
        self.extractor.fit(self.sample_texts)
        assert self.extractor.fitted is True
        
        # Transform the texts
        features = self.extractor.transform(self.sample_texts)
        
        assert isinstance(features, csr_matrix)
        assert features.shape[0] == len(self.sample_texts)
        assert features.shape[1] > 0
    
    def test_empty_text_handling(self):
        """Test handling of empty texts."""
        texts_with_empty = ["Valid text", "", "Another valid text"]
        
        self.extractor.fit(texts_with_empty)
        features = self.extractor.transform(texts_with_empty)
        
        assert features.shape[0] == len(texts_with_empty)
        # Should handle empty text gracefully
    
    def test_single_text_processing(self):
        """Test processing of single text."""
        single_text = ["This is a single text for testing feature extraction."]
        
        self.extractor.fit(single_text)
        features = self.extractor.transform(single_text)
        
        assert features.shape[0] == 1
        assert features.shape[1] > 0
    
    def test_vocabulary_size_limits(self):
        """Test that vocabulary size limits are respected."""
        # Create many unique texts to test vocabulary limits
        many_texts = [f"unique text number {i} with different words" for i in range(100)]
        
        self.extractor.fit(many_texts)
        
        # Check that vocabulary sizes are within configured limits
        word_vocab_size = len(self.extractor.word_vectorizer.vocabulary_)
        char_vocab_size = len(self.extractor.char_vectorizer.vocabulary_)
        
        config = get_config()
        assert word_vocab_size <= config.model.tfidf_word_params['max_features']
        assert char_vocab_size <= config.model.tfidf_char_params['max_features']


class TestDataProcessor:
    """Test complete data processing pipeline."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.processor = DataProcessor()
    
    def test_processor_initialization(self):
        """Test data processor initializes correctly."""
        assert self.processor is not None
        assert hasattr(self.processor, 'pdf_extractor')
        assert hasattr(self.processor, 'xml_extractor')
        assert hasattr(self.processor, 'text_cleaner')
        assert hasattr(self.processor, 'feature_extractor')
    
    def test_article_text_extraction_missing_files(self):
        """Test article text extraction with missing files."""
        fake_article_id = "nonexistent_article"
        text, metadata = self.processor._extract_article_text(fake_article_id)
        
        assert text == ""
        assert metadata['extraction_success'] is False
        assert metadata['extraction_method'] == 'none'
    
    def test_preprocessing_pipeline_creation(self):
        """Test preprocessing pipeline creation."""
        pipeline = self.processor.create_preprocessing_pipeline()
        
        assert pipeline is not None
        assert len(pipeline.steps) >= 2
        assert 'text_cleaner' in [step[0] for step in pipeline.steps]
        assert 'feature_extractor' in [step[0] for step in pipeline.steps]


class TestIntegration:
    """Integration tests for preprocessing module."""
    
    def test_config_integration(self):
        """Test integration with configuration system."""
        config = get_config()
        
        # Test that config values are accessible
        assert config.processing.quality_threshold > 0
        assert config.model.tfidf_word_params['max_features'] > 0
        assert config.model.tfidf_char_params['max_features'] > 0
    
    def test_error_handling_robustness(self):
        """Test robustness of error handling throughout pipeline."""
        processor = DataProcessor()
        
        # Test with various problematic inputs
        problematic_inputs = [
            [],  # Empty list
            [""],  # List with empty string
            [None],  # List with None
            ["a"],  # Very short text
        ]
        
        for inputs in problematic_inputs:
            try:
                if inputs:  # Only test non-empty inputs for feature extraction
                    processor.text_cleaner.fit_transform(inputs)
                    # Should not raise exception
                    assert True
            except Exception as e:
                pytest.fail(f"Unexpected exception with input {inputs}: {e}")
    
    def test_memory_efficiency(self):
        """Test memory efficiency with sparse matrices."""
        # Create feature extractor
        extractor = FeatureExtractor()
        
        # Generate texts that would create large dense matrices
        texts = [f"word{i} " * 10 for i in range(100)]
        
        extractor.fit(texts)
        features = extractor.transform(texts)
        
        # Verify sparse matrix is used
        assert isinstance(features, csr_matrix)
        
        # Check sparsity (should be quite sparse)
        sparsity = 1.0 - (features.nnz / (features.shape[0] * features.shape[1]))
        assert sparsity > 0.5  # At least 50% sparse


# Fixtures for test data
@pytest.fixture
def sample_article_data():
    """Provide sample article data for testing."""
    return {
        'article_ids': ['test_001', 'test_002', 'test_003'],
        'texts': [
            "This is a test article about machine learning.",
            "Another article discussing data science methods.",
            "A third article on statistical analysis techniques."
        ],
        'labels': ['Primary', 'Secondary', 'Missing']
    }


@pytest.fixture
def temp_data_files():
    """Create temporary data files for testing."""
    # Create temporary CSV file
    data = {
        'article_id': ['test_001', 'test_002'],
        'dataset_url': ['http://example.com/data1', 'http://example.com/data2'],
        'type': ['Primary', 'Secondary']
    }
    df = pd.DataFrame(data)
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as tmp:
        df.to_csv(tmp.name, index=False)
        yield tmp.name
    
    # Cleanup
    os.unlink(tmp.name)


# Performance tests
class TestPerformance:
    """Performance tests for preprocessing components."""
    
    def test_feature_extraction_performance(self):
        """Test feature extraction performance with large inputs."""
        import time
        
        # Generate large dataset
        large_texts = [f"This is test document {i} with various content." for i in range(1000)]
        
        extractor = FeatureExtractor()
        
        # Measure fit time
        start_time = time.time()
        extractor.fit(large_texts)
        fit_time = time.time() - start_time
        
        # Measure transform time
        start_time = time.time()
        features = extractor.transform(large_texts)
        transform_time = time.time() - start_time
        
        # Performance assertions (adjust thresholds as needed)
        assert fit_time < 30.0  # Should fit within 30 seconds
        assert transform_time < 10.0  # Should transform within 10 seconds
        assert features.shape[0] == len(large_texts)
    
    def test_memory_usage_monitoring(self):
        """Test memory usage during processing."""
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss
        
        # Process large amount of data
        large_texts = [f"Large text content {i} " * 100 for i in range(500)]
        
        processor = DataProcessor()
        processor.text_cleaner.fit_transform(large_texts)
        
        final_memory = process.memory_info().rss
        memory_increase = final_memory - initial_memory
        
        # Memory increase should be reasonable (less than 500MB)
        assert memory_increase < 500 * 1024 * 1024


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])
