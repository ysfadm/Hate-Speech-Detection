"""
Hate Speech Detection Package

A professional machine learning application for detecting hate speech in text.
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__description__ = "Hate Speech Detection System using NLP and ML"

from .preprocessor import TextPreprocessor
from .model import HateSpeechDetectionModel, ModelEnsemble

__all__ = [
    'TextPreprocessor',
    'HateSpeechDetectionModel',
    'ModelEnsemble'
]
