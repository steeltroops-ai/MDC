"""
Setup script for Make Data Count ML Project
Enables pip installation and package distribution
"""

from setuptools import setup, find_packages
from pathlib import Path
import re

# Read version from config.py
def get_version():
    """Extract version from config.py"""
    config_file = Path(__file__).parent / "config.py"
    if config_file.exists():
        content = config_file.read_text()
        version_match = re.search(r"__version__\s*=\s*['\"]([^'\"]*)['\"]", content)
        if version_match:
            return version_match.group(1)
    return "0.1.0"

# Read long description from README
def get_long_description():
    """Get long description from README.md"""
    readme_file = Path(__file__).parent / "README.md"
    if readme_file.exists():
        return readme_file.read_text(encoding="utf-8")
    return "Make Data Count: Scientific Citation Classification"

# Read requirements
def get_requirements():
    """Parse requirements.txt"""
    requirements_file = Path(__file__).parent / "requirements.txt"
    if requirements_file.exists():
        with open(requirements_file) as f:
            requirements = []
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and not line.startswith('-'):
                    # Handle version specifiers
                    if '==' in line:
                        requirements.append(line)
                    elif '>=' in line:
                        requirements.append(line)
                    else:
                        requirements.append(line)
            return requirements
    return []

# Development requirements
dev_requirements = [
    "pytest>=7.4.0",
    "pytest-cov>=4.1.0",
    "black>=23.7.0",
    "flake8>=6.0.0",
    "mypy>=1.5.1",
    "pre-commit>=3.3.3",
    "jupyter>=1.0.0",
    "jupyterlab>=4.0.5",
    "ipywidgets>=8.0.7",
    "notebook>=7.0.2",
]

# Documentation requirements
docs_requirements = [
    "sphinx>=7.1.2",
    "sphinx-rtd-theme>=1.3.0",
    "mkdocs>=1.5.2",
]

# API requirements
api_requirements = [
    "fastapi>=0.101.0",
    "uvicorn>=0.23.2",
    "pydantic>=2.1.1",
]

# Cloud requirements
cloud_requirements = [
    "boto3>=1.28.25",
    "google-cloud-storage>=2.10.0",
    "azure-storage-blob>=12.17.0",
]

setup(
    name="mdc-ml",
    version=get_version(),
    author="ML Enhancement Team",
    author_email="team@example.com",
    description="Make Data Count: Scientific Citation Classification with Multi-Task Learning",
    long_description=get_long_description(),
    long_description_content_type="text/markdown",
    url="https://github.com/your-org/make-data-count",
    project_urls={
        "Bug Reports": "https://github.com/your-org/make-data-count/issues",
        "Source": "https://github.com/your-org/make-data-count",
        "Documentation": "https://make-data-count.readthedocs.io/",
    },
    packages=find_packages(exclude=["tests", "tests.*", "docs", "docs.*"]),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Text Processing :: Linguistic",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.9",
    install_requires=get_requirements(),
    extras_require={
        "dev": dev_requirements,
        "docs": docs_requirements,
        "api": api_requirements,
        "cloud": cloud_requirements,
        "all": dev_requirements + docs_requirements + api_requirements + cloud_requirements,
    },
    entry_points={
        "console_scripts": [
            "mdc-train=models:main",
            "mdc-evaluate=evaluation:main",
            "mdc-preprocess=preprocessing:main",
            "mdc-visualize=visualization:main",
        ],
    },
    include_package_data=True,
    package_data={
        "mdc": [
            "data/*.csv",
            "configs/*.yaml",
            "configs/*.json",
        ],
    },
    zip_safe=False,
    keywords=[
        "machine learning",
        "natural language processing",
        "scientific literature",
        "citation classification",
        "transformers",
        "scibert",
        "multi-task learning",
        "ensemble methods",
    ],
    # Additional metadata
    platforms=["any"],
    license="MIT",
    
    # Testing configuration
    test_suite="tests",
    tests_require=[
        "pytest>=7.4.0",
        "pytest-cov>=4.1.0",
    ],
    
    # Command line interface
    scripts=[],
    
    # Data files
    data_files=[
        ("configs", ["config.yaml", "logging.conf"]),
    ],
)

# Installation instructions:
# 
# Development installation:
# pip install -e .
# pip install -e ".[dev]"
# 
# Production installation:
# pip install mdc-ml
# 
# With all extras:
# pip install "mdc-ml[all]"
# 
# From source:
# git clone https://github.com/your-org/make-data-count.git
# cd make-data-count
# pip install -e .
# 
# Build distribution:
# python setup.py sdist bdist_wheel
# 
# Upload to PyPI:
# twine upload dist/*
# 
# Testing:
# python setup.py test
# pytest
# 
# Documentation:
# python setup.py build_sphinx
# 
# Clean build artifacts:
# python setup.py clean --all
# rm -rf build/ dist/ *.egg-info/
