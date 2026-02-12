"""
YOLOv8 Training Script
======================
Train YOLOv8 model for product detection.

Features:
    - Pretrained yolov8n.pt model
    - Configurable hyperparameters
    - Learning rate scheduler
    - Early stopping
    - Metrics logging to CSV
    - Model exporting (ONNX, TorchScript)

Usage:
    python src/train.py
    python src/train.py --epochs 50 --batch 32
    python src/train.py --model yolov8s.pt --imgsz 640
"""

import os
import sys
import argparse
import shutil
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional

import yaml
import torch
import pandas as pd
from loguru import logger
from ultralytics import YOLO

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import (
    setup_logger,
    get_project_paths,
    ensure_dir,
    print_header,
    print_metrics,
    get_device,
    set_seed,
    get_timestamp,
    init_metrics_csv,
    append_metrics_csv,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

# Default training configuration
DEFAULT_CONFIG = {
    # Model
    "model": "yolov8n.pt",
    
    # Training
    "epochs": 20,
    "batch": 16,
    "imgsz": 640,
    "patience": 5,
    
    # Optimizer
    "optimizer": "Adam",
    "lr0": 0.001,
    "lrf": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    
    # Learning rate scheduler
    "cos_lr": True,
    "warmup_epochs": 3.0,
    "warmup_momentum": 0.8,
    "warmup_bias_lr": 0.1,
    
    # Data augmentation
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    "degrees": 0.0,
    "translate": 0.1,
    "scale": 0.5,
    "shear": 0.0,
    "perspective": 0.0,
    "flipud": 0.0,
    "fliplr": 0.5,
    "mosaic": 1.0,
    "mixup": 0.0,
    "copy_paste": 0.0,
    
    # Misc
    "seed": 42,
    "workers": 8,
    "amp": True,
    "verbose": True,
}


# =============================================================================
# TRAINER CLASS
# =============================================================================

class YOLOTrainer:
    """
    YOLOv8 Training Pipeline.
    
    Handles model training, validation, logging, and export.
    
    Attributes:
        config: Training configuration dictionary.
        model: YOLO model instance.
        paths: Project paths dictionary.
        run_dir: Directory for this training run.
    """
    
    def __init__(
        self,
        config: Optional[Dict] = None,
        data_yaml: Optional[str] = None,
    ):
        """
        Initialize the trainer.
        
        Args:
            config: Training configuration dictionary.
            data_yaml: Path to data.yaml configuration file.
        """
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        self.paths = get_project_paths()
        
        # Data configuration
        if data_yaml:
            self.data_yaml = Path(data_yaml)
        else:
            self.data_yaml = self.paths["data_yaml"]
        
        # Create run directory
        self.run_name = f"train_{get_timestamp()}"
        self.run_dir = self.paths["runs"] / self.run_name
        ensure_dir(self.run_dir)
        
        # Set seed for reproducibility
        set_seed(self.config["seed"])
        
        # Initialize model
        self.model = None
        self.results = None
        
        # Metrics logging
        self.metrics_csv = self.run_dir / "metrics.csv"
        
        logger.info(f"Run directory: {self.run_dir}")
        logger.info(f"Data config: {self.data_yaml}")
    
    def setup(self) -> None:
        """Set up training environment."""
        print_header("TRAINING SETUP")
        
        # Check data.yaml exists
        if not self.data_yaml.exists():
            raise FileNotFoundError(f"Data config not found: {self.data_yaml}")
        
        # Load and display data config
        with open(self.data_yaml) as f:
            data_config = yaml.safe_load(f)
        
        logger.info(f"Dataset path: {data_config.get('path', 'N/A')}")
        logger.info(f"Number of classes: {data_config.get('nc', 'N/A')}")
        logger.info(f"Class names: {data_config.get('names', 'N/A')}")
        
        # Check device
        device = get_device()
        
        # Load model
        logger.info(f"Loading model: {self.config['model']}")
        self.model = YOLO(self.config["model"])
        
        # Log training config
        self._log_config()
        
        # Initialize metrics CSV
        init_metrics_csv(
            self.metrics_csv,
            ["epoch", "train_loss", "val_loss", "precision", "recall", "mAP50", "mAP50-95"]
        )
    
    def _log_config(self) -> None:
        """Log training configuration."""
        config_path = self.run_dir / "config.yaml"
        
        with open(config_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)
        
        logger.info(f"Config saved to: {config_path}")
        
        print("\n📋 Training Configuration:")
        print("-" * 40)
        important_keys = ["model", "epochs", "batch", "imgsz", "optimizer", "lr0", "patience"]
        for key in important_keys:
            print(f"   {key}: {self.config.get(key, 'N/A')}")
    
    def train(self) -> Dict:
        """
        Execute model training.
        
        Returns:
            Dict: Training results and metrics.
        """
        print_header("TRAINING STARTED")
        
        logger.info(f"Starting training for {self.config['epochs']} epochs...")
        
        # Training arguments
        train_args = {
            "data": str(self.data_yaml),
            "epochs": self.config["epochs"],
            "batch": self.config["batch"],
            "imgsz": self.config["imgsz"],
            "patience": self.config["patience"],
            "device": get_device(),
            "workers": self.config["workers"],
            "project": str(self.paths["runs"]),
            "name": self.run_name,
            "exist_ok": True,
            "pretrained": True,
            "optimizer": self.config["optimizer"],
            "verbose": self.config["verbose"],
            "seed": self.config["seed"],
            "deterministic": True,
            "cos_lr": self.config["cos_lr"],
            "lr0": self.config["lr0"],
            "lrf": self.config["lrf"],
            "momentum": self.config["momentum"],
            "weight_decay": self.config["weight_decay"],
            "warmup_epochs": self.config["warmup_epochs"],
            "warmup_momentum": self.config["warmup_momentum"],
            "warmup_bias_lr": self.config["warmup_bias_lr"],
            "hsv_h": self.config["hsv_h"],
            "hsv_s": self.config["hsv_s"],
            "hsv_v": self.config["hsv_v"],
            "degrees": self.config["degrees"],
            "translate": self.config["translate"],
            "scale": self.config["scale"],
            "shear": self.config["shear"],
            "perspective": self.config["perspective"],
            "flipud": self.config["flipud"],
            "fliplr": self.config["fliplr"],
            "mosaic": self.config["mosaic"],
            "mixup": self.config["mixup"],
            "copy_paste": self.config["copy_paste"],
            "amp": self.config["amp"],
            "save": True,
            "save_period": -1,
            "val": True,
            "plots": True,
        }
        
        # Run training
        try:
            self.results = self.model.train(**train_args)
            self._process_results()
            return self._get_metrics()
        except Exception as e:
            logger.error(f"Training failed: {e}")
            raise
    
    def _process_results(self) -> None:
        """Process and log training results."""
        print_header("TRAINING COMPLETE")
        
        # Get results file
        results_csv = self.run_dir / "results.csv"
        
        if results_csv.exists():
            df = pd.read_csv(results_csv)
            
            # Clean column names (remove leading/trailing spaces)
            df.columns = df.columns.str.strip()
            
            # Log to our metrics CSV
            for _, row in df.iterrows():
                values = [
                    row.get("epoch", 0),
                    row.get("train/box_loss", 0) + row.get("train/cls_loss", 0),
                    row.get("val/box_loss", 0) + row.get("val/cls_loss", 0),
                    row.get("metrics/precision(B)", 0),
                    row.get("metrics/recall(B)", 0),
                    row.get("metrics/mAP50(B)", 0),
                    row.get("metrics/mAP50-95(B)", 0),
                ]
                append_metrics_csv(self.metrics_csv, values)
        
        # Copy best.pt to project root
        best_model = self.run_dir / "weights" / "best.pt"
        if best_model.exists():
            dst = self.paths["root"] / "best.pt"
            shutil.copy(best_model, dst)
            logger.info(f"Best model copied to: {dst}")
    
    def _get_metrics(self) -> Dict:
        """
        Get final training metrics.
        
        Returns:
            Dict: Dictionary of training metrics.
        """
        metrics = {}
        
        # Read from results.csv
        results_csv = self.run_dir / "results.csv"
        
        if results_csv.exists():
            df = pd.read_csv(results_csv)
            df.columns = df.columns.str.strip()
            
            # Get last epoch metrics
            last = df.iloc[-1]
            
            metrics = {
                "precision": last.get("metrics/precision(B)", 0),
                "recall": last.get("metrics/recall(B)", 0),
                "mAP50": last.get("metrics/mAP50(B)", 0),
                "mAP50-95": last.get("metrics/mAP50-95(B)", 0),
                "epochs_trained": len(df),
            }
        
        return metrics
    
    def validate(self) -> Dict:
        """
        Run validation on the trained model.
        
        Returns:
            Dict: Validation metrics.
        """
        print_header("VALIDATION")
        
        if self.model is None:
            raise RuntimeError("Model not loaded. Run setup() first.")
        
        # Load best weights
        best_model = self.run_dir / "weights" / "best.pt"
        if best_model.exists():
            self.model = YOLO(str(best_model))
        
        # Run validation
        results = self.model.val(
            data=str(self.data_yaml),
            imgsz=self.config["imgsz"],
            batch=self.config["batch"],
            device=get_device(),
            save_json=True,
            plots=True,
        )
        
        metrics = {
            "precision": results.box.mp,
            "recall": results.box.mr,
            "mAP50": results.box.map50,
            "mAP50-95": results.box.map,
        }
        
        print_metrics(metrics, "Validation Results")
        
        return metrics
    
    def export(self, formats: list = None) -> Dict[str, Path]:
        """
        Export model to various formats.
        
        Args:
            formats: List of export formats ('onnx', 'torchscript', etc.)
            
        Returns:
            Dict[str, Path]: Mapping of format to exported file path.
        """
        print_header("EXPORTING MODEL")
        
        if formats is None:
            formats = ["onnx", "torchscript"]
        
        # Load best model
        best_model = self.run_dir / "weights" / "best.pt"
        if not best_model.exists():
            best_model = self.paths["root"] / "best.pt"
        
        if not best_model.exists():
            raise FileNotFoundError("No trained model found. Run training first.")
        
        model = YOLO(str(best_model))
        exported = {}
        
        for fmt in formats:
            logger.info(f"Exporting to {fmt}...")
            try:
                path = model.export(format=fmt, imgsz=self.config["imgsz"])
                exported[fmt] = Path(path)
                logger.info(f"   Exported: {path}")
            except Exception as e:
                logger.error(f"   Failed to export {fmt}: {e}")
        
        return exported


# =============================================================================
# CLI INTERFACE
# =============================================================================

def parse_args() -> argparse.Namespace:
    """
    Parse command line arguments.
    
    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 model for product detection",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    # Model
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_CONFIG["model"],
        help="Pretrained model (yolov8n.pt, yolov8s.pt, etc.)",
    )
    
    # Training
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"])
    parser.add_argument("--batch", type=int, default=DEFAULT_CONFIG["batch"])
    parser.add_argument("--imgsz", type=int, default=DEFAULT_CONFIG["imgsz"])
    parser.add_argument("--patience", type=int, default=DEFAULT_CONFIG["patience"])
    
    # Optimizer
    parser.add_argument(
        "--optimizer",
        type=str,
        default=DEFAULT_CONFIG["optimizer"],
        choices=["SGD", "Adam", "AdamW", "auto"],
    )
    parser.add_argument("--lr", type=float, default=DEFAULT_CONFIG["lr0"])
    
    # Data
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to data.yaml",
    )
    
    # Options
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG["seed"])
    parser.add_argument("--workers", type=int, default=DEFAULT_CONFIG["workers"])
    parser.add_argument("--no-amp", action="store_true", help="Disable AMP")
    
    # Export
    parser.add_argument(
        "--export",
        type=str,
        nargs="+",
        default=None,
        help="Export formats (onnx, torchscript)",
    )
    
    # Validation only
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only run validation",
    )
    
    return parser.parse_args()


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main entry point for training."""
    setup_logger()
    
    args = parse_args()
    
    # Build config from args
    config = {
        "model": args.model,
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "patience": args.patience,
        "optimizer": args.optimizer,
        "lr0": args.lr,
        "seed": args.seed,
        "workers": args.workers,
        "amp": not args.no_amp,
    }
    
    # Create trainer
    trainer = YOLOTrainer(config=config, data_yaml=args.data)
    
    # Setup
    trainer.setup()
    
    # Validate only mode
    if args.validate_only:
        metrics = trainer.validate()
        return
    
    # Train
    metrics = trainer.train()
    print_metrics(metrics, "Final Training Metrics")
    
    # Validate
    val_metrics = trainer.validate()
    
    # Export if requested
    if args.export:
        trainer.export(formats=args.export)
    
    print(f"\n✅ Training complete!")
    print(f"📁 Results saved to: {trainer.run_dir}")
    print(f"📦 Best model: {trainer.paths['root'] / 'best.pt'}")


if __name__ == "__main__":
    main()
