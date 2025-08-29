"""
Production Deployment Framework for Make Data Count ML Project

This module provides comprehensive deployment capabilities including API endpoints,
model serving, monitoring, and scalability features for enterprise production use.

Author: ML Enhancement Team
Date: 2024
"""

import logging
import os
import time
from typing import Dict, List, Optional, Tuple, Any, Union
from pathlib import Path
import json
import asyncio
from datetime import datetime

# FastAPI and web framework
try:
    from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
    from pydantic import BaseModel, Field
    import uvicorn
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False
    logging.warning("FastAPI not available. API deployment features disabled.")

# Monitoring and metrics
try:
    import psutil
    MONITORING_AVAILABLE = True
except ImportError:
    MONITORING_AVAILABLE = False
    logging.warning("psutil not available. System monitoring disabled.")

# Model serving
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from config import get_config
from utils import timer, safe_execute, get_system_info
from models import EnsembleClassifier
from preprocessing import DataProcessor
from evaluation import evaluate_model_performance
from privacy_ethics import DataAnonymizer

# Configure logging
logger = logging.getLogger(__name__)


# Pydantic models for API
if FASTAPI_AVAILABLE:
    class PredictionRequest(BaseModel):
        """Request model for citation classification."""
        texts: List[str] = Field(..., description="List of text strings to classify")
        article_ids: Optional[List[str]] = Field(None, description="Optional article IDs")
        anonymize: bool = Field(False, description="Whether to anonymize input data")
        return_probabilities: bool = Field(False, description="Whether to return prediction probabilities")
        
        class Config:
            schema_extra = {
                "example": {
                    "texts": [
                        "The dataset contains protein structures from PDB database.",
                        "We used the ImageNet dataset for training our model."
                    ],
                    "article_ids": ["article_001", "article_002"],
                    "anonymize": False,
                    "return_probabilities": True
                }
            }

    class PredictionResponse(BaseModel):
        """Response model for citation classification."""
        predictions: List[str] = Field(..., description="Predicted citation types")
        probabilities: Optional[List[List[float]]] = Field(None, description="Prediction probabilities")
        confidence_scores: List[float] = Field(..., description="Confidence scores for predictions")
        processing_time: float = Field(..., description="Processing time in seconds")
        model_version: str = Field(..., description="Model version used")
        anonymized: bool = Field(..., description="Whether input was anonymized")

    class HealthResponse(BaseModel):
        """Health check response model."""
        status: str = Field(..., description="Service status")
        timestamp: str = Field(..., description="Current timestamp")
        version: str = Field(..., description="Service version")
        model_loaded: bool = Field(..., description="Whether model is loaded")
        system_info: Dict[str, Any] = Field(..., description="System information")

    class MetricsResponse(BaseModel):
        """Metrics response model."""
        total_requests: int = Field(..., description="Total number of requests processed")
        average_response_time: float = Field(..., description="Average response time in seconds")
        error_rate: float = Field(..., description="Error rate percentage")
        system_metrics: Dict[str, Any] = Field(..., description="System resource metrics")


class ModelServer:
    """
    Production model server with caching, monitoring, and error handling.
    """
    
    def __init__(self, model_path: Optional[str] = None):
        self.model = None
        self.model_version = "1.0.0"
        self.model_loaded = False
        self.data_processor = None
        self.anonymizer = None
        
        # Performance tracking
        self.request_count = 0
        self.total_processing_time = 0.0
        self.error_count = 0
        self.start_time = time.time()
        
        # Load model if path provided
        if model_path:
            self.load_model(model_path)
    
    @timer
    def load_model(self, model_path: str) -> bool:
        """
        Load trained model from file.
        
        Args:
            model_path: Path to saved model file
            
        Returns:
            True if model loaded successfully
        """
        try:
            model_file = Path(model_path)
            if not model_file.exists():
                logger.error(f"Model file not found: {model_path}")
                return False
            
            # Load model
            self.model = joblib.load(model_path)
            
            # Initialize data processor
            self.data_processor = DataProcessor()
            
            # Initialize anonymizer
            self.anonymizer = DataAnonymizer(anonymization_level='standard')
            self.anonymizer.fit([])  # Fit with empty data (rules-based)
            
            self.model_loaded = True
            logger.info(f"Model loaded successfully from {model_path}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            self.model_loaded = False
            return False
    
    @timer
    def predict(self, texts: List[str], anonymize: bool = False,
                return_probabilities: bool = False) -> Dict[str, Any]:
        """
        Make predictions on input texts.
        
        Args:
            texts: List of text strings to classify
            anonymize: Whether to anonymize input data
            return_probabilities: Whether to return prediction probabilities
            
        Returns:
            Dictionary with predictions and metadata
        """
        if not self.model_loaded:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        start_time = time.time()
        
        try:
            # Anonymize if requested
            processed_texts = texts
            if anonymize and self.anonymizer:
                processed_texts = self.anonymizer.transform(texts)
            
            # Preprocess texts (simplified for API)
            # In production, you'd use the full preprocessing pipeline
            cleaned_texts = [str(text) if text else "" for text in processed_texts]
            
            # Make predictions
            predictions = self.model.predict(cleaned_texts)
            
            # Get probabilities if requested
            probabilities = None
            if return_probabilities and hasattr(self.model, 'predict_proba'):
                try:
                    probabilities = self.model.predict_proba(cleaned_texts).tolist()
                except Exception as e:
                    logger.warning(f"Could not get probabilities: {str(e)}")
            
            # Calculate confidence scores (simplified)
            if probabilities:
                confidence_scores = [max(probs) for probs in probabilities]
            else:
                confidence_scores = [0.8] * len(predictions)  # Default confidence
            
            processing_time = time.time() - start_time
            
            # Update metrics
            self.request_count += 1
            self.total_processing_time += processing_time
            
            result = {
                'predictions': predictions.tolist() if hasattr(predictions, 'tolist') else list(predictions),
                'probabilities': probabilities,
                'confidence_scores': confidence_scores,
                'processing_time': processing_time,
                'model_version': self.model_version,
                'anonymized': anonymize
            }
            
            logger.info(f"Processed {len(texts)} texts in {processing_time:.3f}s")
            
            return result
            
        except Exception as e:
            self.error_count += 1
            logger.error(f"Prediction error: {str(e)}")
            raise
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get server performance metrics."""
        uptime = time.time() - self.start_time
        avg_response_time = (self.total_processing_time / self.request_count 
                           if self.request_count > 0 else 0.0)
        error_rate = (self.error_count / self.request_count * 100 
                     if self.request_count > 0 else 0.0)
        
        metrics = {
            'total_requests': self.request_count,
            'average_response_time': avg_response_time,
            'error_rate': error_rate,
            'uptime_seconds': uptime,
            'model_loaded': self.model_loaded,
            'model_version': self.model_version
        }
        
        # Add system metrics if available
        if MONITORING_AVAILABLE:
            try:
                process = psutil.Process()
                metrics['system_metrics'] = {
                    'cpu_percent': process.cpu_percent(),
                    'memory_percent': process.memory_percent(),
                    'memory_mb': process.memory_info().rss / 1024 / 1024,
                    'num_threads': process.num_threads()
                }
            except Exception as e:
                logger.warning(f"Could not get system metrics: {str(e)}")
                metrics['system_metrics'] = {}
        
        return metrics
    
    def health_check(self) -> Dict[str, Any]:
        """Perform health check."""
        return {
            'status': 'healthy' if self.model_loaded else 'unhealthy',
            'timestamp': datetime.now().isoformat(),
            'version': self.model_version,
            'model_loaded': self.model_loaded,
            'system_info': get_system_info() if MONITORING_AVAILABLE else {}
        }


# Global model server instance
model_server = ModelServer()

# FastAPI application
if FASTAPI_AVAILABLE:
    app = FastAPI(
        title="Make Data Count ML API",
        description="Scientific Citation Classification API",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc"
    )
    
    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure appropriately for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Security
    security = HTTPBearer()
    
    def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
        """Verify API token (simplified - implement proper auth in production)."""
        # In production, implement proper JWT validation
        if credentials.credentials != "your-api-token":
            raise HTTPException(status_code=401, detail="Invalid token")
        return credentials.credentials
    
    @app.on_event("startup")
    async def startup_event():
        """Initialize model on startup."""
        logger.info("Starting Make Data Count ML API...")
        
        # Try to load model from default location
        model_path = "models/ensemble_final.joblib"
        if Path(model_path).exists():
            model_server.load_model(model_path)
        else:
            logger.warning(f"Model file not found at {model_path}. API will start without loaded model.")
    
    @app.get("/health", response_model=HealthResponse)
    async def health_check():
        """Health check endpoint."""
        health_data = model_server.health_check()
        return HealthResponse(**health_data)
    
    @app.get("/metrics", response_model=MetricsResponse)
    async def get_metrics():
        """Get API metrics."""
        metrics_data = model_server.get_metrics()
        return MetricsResponse(**metrics_data)
    
    @app.post("/predict", response_model=PredictionResponse)
    async def predict(
        request: PredictionRequest,
        background_tasks: BackgroundTasks,
        token: str = Depends(verify_token)
    ):
        """
        Classify citation types for input texts.
        """
        if not model_server.model_loaded:
            raise HTTPException(status_code=503, detail="Model not loaded")
        
        if not request.texts:
            raise HTTPException(status_code=400, detail="No texts provided")
        
        if len(request.texts) > 100:  # Rate limiting
            raise HTTPException(status_code=400, detail="Too many texts (max 100)")
        
        try:
            result = model_server.predict(
                texts=request.texts,
                anonymize=request.anonymize,
                return_probabilities=request.return_probabilities
            )
            
            # Log request in background
            background_tasks.add_task(
                log_prediction_request,
                len(request.texts),
                result['processing_time']
            )
            
            return PredictionResponse(**result)
            
        except Exception as e:
            logger.error(f"Prediction API error: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
    
    @app.post("/load_model")
    async def load_model(model_path: str, token: str = Depends(verify_token)):
        """Load a model from specified path."""
        success = model_server.load_model(model_path)
        
        if success:
            return {"status": "success", "message": f"Model loaded from {model_path}"}
        else:
            raise HTTPException(status_code=500, detail="Failed to load model")
    
    async def log_prediction_request(num_texts: int, processing_time: float):
        """Background task to log prediction requests."""
        logger.info(f"Prediction request: {num_texts} texts, {processing_time:.3f}s")


class DeploymentManager:
    """
    Comprehensive deployment management for production environments.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        self.config = get_config()
        self.deployment_config = self._load_deployment_config(config_path)
        
    def _load_deployment_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        """Load deployment-specific configuration."""
        default_config = {
            'api': {
                'host': '0.0.0.0',
                'port': 8000,
                'workers': 1,
                'reload': False,
                'log_level': 'info'
            },
            'model': {
                'path': 'models/ensemble_final.joblib',
                'cache_size': 100,
                'batch_size': 32
            },
            'monitoring': {
                'enable_metrics': True,
                'log_requests': True,
                'health_check_interval': 30
            },
            'security': {
                'enable_auth': True,
                'api_key': 'your-api-token',
                'rate_limit': 100
            }
        }
        
        if config_path and Path(config_path).exists():
            try:
                with open(config_path, 'r') as f:
                    custom_config = json.load(f)
                # Merge configurations
                default_config.update(custom_config)
            except Exception as e:
                logger.warning(f"Could not load deployment config: {str(e)}")
        
        return default_config
    
    def start_api_server(self):
        """Start the FastAPI server."""
        if not FASTAPI_AVAILABLE:
            raise RuntimeError("FastAPI not available. Install with: pip install fastapi uvicorn")
        
        api_config = self.deployment_config['api']
        
        logger.info(f"Starting API server on {api_config['host']}:{api_config['port']}")
        
        uvicorn.run(
            "deployment:app",
            host=api_config['host'],
            port=api_config['port'],
            workers=api_config['workers'],
            reload=api_config['reload'],
            log_level=api_config['log_level']
        )
    
    def deploy_docker(self, image_name: str = "mdc-ml", tag: str = "latest"):
        """Deploy using Docker."""
        logger.info(f"Deploying Docker container: {image_name}:{tag}")
        
        # This would typically involve Docker API calls
        # For now, we'll provide the commands
        commands = [
            f"docker build -t {image_name}:{tag} .",
            f"docker run -d --name mdc-ml-prod -p 8000:8000 {image_name}:{tag}"
        ]
        
        logger.info("Docker deployment commands:")
        for cmd in commands:
            logger.info(f"  {cmd}")
        
        return commands
    
    def deploy_kubernetes(self, namespace: str = "default"):
        """Generate Kubernetes deployment configuration."""
        k8s_config = {
            'apiVersion': 'apps/v1',
            'kind': 'Deployment',
            'metadata': {
                'name': 'mdc-ml-deployment',
                'namespace': namespace
            },
            'spec': {
                'replicas': 3,
                'selector': {
                    'matchLabels': {
                        'app': 'mdc-ml'
                    }
                },
                'template': {
                    'metadata': {
                        'labels': {
                            'app': 'mdc-ml'
                        }
                    },
                    'spec': {
                        'containers': [{
                            'name': 'mdc-ml',
                            'image': 'mdc-ml:latest',
                            'ports': [{
                                'containerPort': 8000
                            }],
                            'env': [{
                                'name': 'LOG_LEVEL',
                                'value': 'INFO'
                            }],
                            'resources': {
                                'requests': {
                                    'memory': '1Gi',
                                    'cpu': '500m'
                                },
                                'limits': {
                                    'memory': '2Gi',
                                    'cpu': '1000m'
                                }
                            }
                        }]
                    }
                }
            }
        }
        
        # Save to file
        with open('k8s-deployment.yaml', 'w') as f:
            import yaml
            yaml.dump(k8s_config, f, default_flow_style=False)
        
        logger.info("Kubernetes deployment configuration saved to k8s-deployment.yaml")
        
        return k8s_config


def create_production_deployment(model_path: str, config_path: Optional[str] = None) -> DeploymentManager:
    """
    Create production deployment setup.
    
    Args:
        model_path: Path to trained model
        config_path: Optional deployment configuration file
        
    Returns:
        Configured deployment manager
    """
    # Load model into server
    model_server.load_model(model_path)
    
    # Create deployment manager
    deployment_manager = DeploymentManager(config_path)
    
    logger.info("Production deployment setup completed")
    
    return deployment_manager


if __name__ == "__main__":
    # Example usage
    if FASTAPI_AVAILABLE:
        # Start development server
        logger.info("Starting development server...")
        uvicorn.run("deployment:app", host="127.0.0.1", port=8000, reload=True)
    else:
        logger.error("FastAPI not available. Install with: pip install fastapi uvicorn")
