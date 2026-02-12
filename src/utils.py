"""
Utility Functions for YOLOv8 Product Detection
===============================================
Common utility functions used across the pipeline.

Functions:
    - setup_logger: Configure logging
    - get_project_paths: Get project directory paths
    - load_config: Load YAML configuration
    - save_config: Save YAML configuration
    - ensure_dir: Ensure directory exists
    - get_device: Get available compute device
    - set_seed: Set random seed for reproducibility
"""

import os
import sys
import yaml
import random
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from loguru import logger


# =============================================================================
# PROJECT PATHS
# =============================================================================

def get_project_root() -> Path:
    """
    Get the project root directory.
    
    Returns:
        Path: Project root directory path.
    """
    return Path(__file__).parent.parent


def get_project_paths() -> Dict[str, Path]:
    """
    Get all important project directory paths.
    
    Returns:
        Dict[str, Path]: Dictionary containing project paths.
    """
    root = get_project_root()
    
    paths = {
        "root": root,
        "src": root / "src",
        "dataset": root / "dataset",
        "images_train": root / "dataset" / "images" / "train",
        "images_val": root / "dataset" / "images" / "val",
        "labels_train": root / "dataset" / "labels" / "train",
        "labels_val": root / "dataset" / "labels" / "val",
        "runs": root / "runs",
        "output": root / "output",
        "data_yaml": root / "dataset" / "data.yaml",
    }
    
    return paths


def ensure_dir(path: Union[str, Path]) -> Path:
    """
    Ensure a directory exists, creating it if necessary.
    
    Args:
        path: Directory path to ensure exists.
        
    Returns:
        Path: The ensured directory path.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================

def setup_logger(
    name: str = "yolov8_detection",
    log_file: Optional[str] = None,
    level: str = "INFO"
) -> logging.Logger:
    """
    Set up a configured logger with console and optional file output.
    
    Args:
        name: Logger name.
        log_file: Optional path to log file.
        level: Logging level (DEBUG, INFO, WARNING, ERROR).
        
    Returns:
        logging.Logger: Configured logger instance.
    """
    # Remove default loguru handler
    logger.remove()
    
    # Add console handler with custom format
    logger.add(
        sys.stdout,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
               "<level>{level: <8}</level> | "
               "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
               "<level>{message}</level>",
        level=level,
        colorize=True,
    )
    
    # Add file handler if specified
    if log_file:
        ensure_dir(Path(log_file).parent)
        logger.add(
            log_file,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
            level=level,
            rotation="10 MB",
            retention="30 days",
        )
    
    return logger


# =============================================================================
# CONFIGURATION MANAGEMENT
# =============================================================================

def load_config(config_path: Union[str, Path]) -> Dict:
    """
    Load a YAML configuration file.
    
    Args:
        config_path: Path to the YAML configuration file.
        
    Returns:
        Dict: Configuration dictionary.
        
    Raises:
        FileNotFoundError: If config file doesn't exist.
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def save_config(config: Dict, output_path: Union[str, Path]) -> None:
    """
    Save a configuration dictionary to a YAML file.
    
    Args:
        config: Configuration dictionary to save.
        output_path: Path to save the YAML file.
    """
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    
    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    
    logger.info(f"Config saved to: {output_path}")


def create_data_yaml(
    dataset_path: Union[str, Path],
    class_names: List[str],
    output_path: Optional[Union[str, Path]] = None
) -> Path:
    """
    Create a data.yaml configuration file for YOLOv8 training.
    
    Args:
        dataset_path: Path to the dataset directory.
        class_names: List of class names.
        output_path: Optional custom output path for data.yaml.
        
    Returns:
        Path: Path to the created data.yaml file.
    """
    dataset_path = Path(dataset_path)
    
    if output_path is None:
        output_path = dataset_path / "data.yaml"
    
    config = {
        "path": str(dataset_path.absolute()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(class_names),
        "names": {i: name for i, name in enumerate(class_names)},
    }
    
    save_config(config, output_path)
    
    return Path(output_path)


# =============================================================================
# DEVICE & REPRODUCIBILITY
# =============================================================================

def get_device() -> str:
    """
    Get the best available compute device.
    
    Returns:
        str: Device string ('cuda', 'mps', or 'cpu').
    """
    if torch.cuda.is_available():
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        logger.info(f"Using GPU: {gpu_name}")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = "mps"
        logger.info("Using Apple Silicon MPS")
    else:
        device = "cpu"
        logger.warning("GPU not available, using CPU")
    
    return device


def set_seed(seed: int = 42) -> None:
    """
    Set random seed for reproducibility across all libraries.
    
    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    logger.info(f"Random seed set to: {seed}")


# =============================================================================
# BOUNDING BOX UTILITIES
# =============================================================================

def xyxy_to_yolo(
    bbox: Tuple[float, float, float, float],
    img_width: int,
    img_height: int
) -> Tuple[float, float, float, float]:
    """
    Convert bounding box from (x1, y1, x2, y2) to YOLO format.
    
    YOLO format: (x_center, y_center, width, height) normalized to 0-1.
    
    Args:
        bbox: Bounding box in (x1, y1, x2, y2) format.
        img_width: Image width in pixels.
        img_height: Image height in pixels.
        
    Returns:
        Tuple: Bounding box in YOLO format (x_center, y_center, width, height).
    """
    x1, y1, x2, y2 = bbox
    
    # Calculate center and dimensions
    width = x2 - x1
    height = y2 - y1
    x_center = x1 + width / 2
    y_center = y1 + height / 2
    
    # Normalize to 0-1
    x_center_norm = x_center / img_width
    y_center_norm = y_center / img_height
    width_norm = width / img_width
    height_norm = height / img_height
    
    # Clip to valid range
    x_center_norm = max(0.0, min(1.0, x_center_norm))
    y_center_norm = max(0.0, min(1.0, y_center_norm))
    width_norm = max(0.0, min(1.0, width_norm))
    height_norm = max(0.0, min(1.0, height_norm))
    
    return (x_center_norm, y_center_norm, width_norm, height_norm)


def xywh_to_yolo(
    bbox: Tuple[float, float, float, float],
    img_width: int,
    img_height: int
) -> Tuple[float, float, float, float]:
    """
    Convert bounding box from COCO (x, y, w, h) to YOLO format.
    
    COCO format: (x, y, width, height) where x, y is top-left corner.
    YOLO format: (x_center, y_center, width, height) normalized to 0-1.
    
    Args:
        bbox: Bounding box in COCO format (x, y, w, h).
        img_width: Image width in pixels.
        img_height: Image height in pixels.
        
    Returns:
        Tuple: Bounding box in YOLO format (x_center, y_center, width, height).
    """
    x, y, w, h = bbox
    
    # Calculate center
    x_center = x + w / 2
    y_center = y + h / 2
    
    # Normalize to 0-1
    x_center_norm = x_center / img_width
    y_center_norm = y_center / img_height
    width_norm = w / img_width
    height_norm = h / img_height
    
    # Clip to valid range
    x_center_norm = max(0.0, min(1.0, x_center_norm))
    y_center_norm = max(0.0, min(1.0, y_center_norm))
    width_norm = max(0.0, min(1.0, width_norm))
    height_norm = max(0.0, min(1.0, height_norm))
    
    return (x_center_norm, y_center_norm, width_norm, height_norm)


def yolo_to_xyxy(
    bbox: Tuple[float, float, float, float],
    img_width: int,
    img_height: int
) -> Tuple[int, int, int, int]:
    """
    Convert bounding box from YOLO format to (x1, y1, x2, y2).
    
    Args:
        bbox: Bounding box in YOLO format (x_center, y_center, width, height).
        img_width: Image width in pixels.
        img_height: Image height in pixels.
        
    Returns:
        Tuple: Bounding box in (x1, y1, x2, y2) format.
    """
    x_center, y_center, width, height = bbox
    
    # Denormalize
    x_center *= img_width
    y_center *= img_height
    width *= img_width
    height *= img_height
    
    # Calculate corners
    x1 = int(x_center - width / 2)
    y1 = int(y_center - height / 2)
    x2 = int(x_center + width / 2)
    y2 = int(y_center + height / 2)
    
    return (x1, y1, x2, y2)


# =============================================================================
# FILE UTILITIES
# =============================================================================

def get_image_files(directory: Union[str, Path]) -> List[Path]:
    """
    Get all image files in a directory.
    
    Args:
        directory: Directory path to search.
        
    Returns:
        List[Path]: List of image file paths.
    """
    directory = Path(directory)
    extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
    
    image_files = []
    for ext in extensions:
        image_files.extend(directory.glob(f"*{ext}"))
        image_files.extend(directory.glob(f"*{ext.upper()}"))
    
    return sorted(image_files)


def get_timestamp() -> str:
    """
    Get current timestamp string for file naming.
    
    Returns:
        str: Timestamp in YYYYMMDD_HHMMSS format.
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# =============================================================================
# METRICS CSV LOGGING
# =============================================================================

def init_metrics_csv(
    csv_path: Union[str, Path],
    columns: List[str]
) -> None:
    """
    Initialize a CSV file for metrics logging.
    
    Args:
        csv_path: Path to the CSV file.
        columns: List of column names.
    """
    csv_path = Path(csv_path)
    ensure_dir(csv_path.parent)
    
    with open(csv_path, 'w') as f:
        f.write(','.join(columns) + '\n')


def append_metrics_csv(
    csv_path: Union[str, Path],
    values: List
) -> None:
    """
    Append a row of metrics to a CSV file.
    
    Args:
        csv_path: Path to the CSV file.
        values: List of values to append.
    """
    csv_path = Path(csv_path)
    
    with open(csv_path, 'a') as f:
        f.write(','.join(map(str, values)) + '\n')


# =============================================================================
# PRINT UTILITIES
# =============================================================================

def print_header(title: str, width: int = 60) -> None:
    """
    Print a formatted header box.
    
    Args:
        title: Header title text.
        width: Box width in characters.
    """
    print("\n" + "=" * width)
    print(f"   {title}")
    print("=" * width)


def print_metrics(metrics: Dict[str, float], title: str = "Metrics") -> None:
    """
    Print metrics in a formatted table.
    
    Args:
        metrics: Dictionary of metric name to value.
        title: Table title.
    """
    print(f"\n📊 {title}:")
    print("-" * 40)
    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"   • {name}: {value:.4f}")
        else:
            print(f"   • {name}: {value}")


if __name__ == "__main__":
    # Test utilities
    setup_logger()
    logger.info("Testing utility functions...")
    
    # Test project paths
    paths = get_project_paths()
    for name, path in paths.items():
        logger.info(f"{name}: {path}")
    
    # Test device detection
    device = get_device()
    logger.info(f"Device: {device}")
    
    # Test bbox conversion
    bbox_xyxy = (100, 50, 200, 150)
    bbox_yolo = xyxy_to_yolo(bbox_xyxy, 640, 480)
    logger.info(f"XYXY {bbox_xyxy} -> YOLO {bbox_yolo}")
    
    logger.info("Utility tests completed!")
