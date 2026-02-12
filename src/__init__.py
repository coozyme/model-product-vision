"""
YOLOv8 Product Detection - Source Package
==========================================
Production-ready object detection pipeline for retail products.

Modules:
    - download_dataset: Download dataset from HuggingFace
    - convert_to_yolo: Convert annotations to YOLO format
    - split_dataset: Split data into train/val sets
    - train: Model training pipeline
    - evaluate: Model evaluation and metrics
    - inference: Single image inference
    - utils: Utility functions

Author: AI Assistant
Version: 1.0.0
"""

__version__ = "1.0.0"
__author__ = "AI Assistant"

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
RUNS_DIR = PROJECT_ROOT / "runs"
OUTPUT_DIR = PROJECT_ROOT / "output"

# Ensure directories exist
for dir_path in [DATASET_DIR, RUNS_DIR, OUTPUT_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)
