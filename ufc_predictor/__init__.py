"""
UFC Fight Prediction Package
============================
A 4-model ensemble for UFC fight prediction with consensus voting.
"""

from .pipeline import (
    Config,
    Pipeline,
    DataCleaner,
    FeatureEngineer,
    ModelTrainer,
    Evaluator,
    Backtester,
    SiameseNet,
)

__version__ = "1.0.0"
__all__ = [
    "Config",
    "Pipeline", 
    "DataCleaner",
    "FeatureEngineer",
    "ModelTrainer",
    "Evaluator",
    "Backtester",
    "SiameseNet",
]
