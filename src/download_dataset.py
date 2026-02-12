"""
Dataset Downloader for YOLOv8 Product Detection
================================================
Download retail object detection dataset from HuggingFace.

This script handles:
    - Downloading dataset from HuggingFace Hub
    - Saving raw data to local directory
    - Basic dataset statistics and validation

Usage:
    python src/download_dataset.py
    python src/download_dataset.py --dataset "dataset_name"
    python src/download_dataset.py --output ./data/raw
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image
from tqdm import tqdm
from loguru import logger

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import (
    setup_logger,
    get_project_paths,
    ensure_dir,
    print_header,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

# Available datasets from HuggingFace
AVAILABLE_DATASETS = {
    "sku110k": {
        "name": "Amirh87/sku110k",
        "description": "SKU-110K retail product detection dataset",
        "classes": ["product"],
        "annotation_format": "huggingface",
    },
    "grocery": {
        "name": "Francesco/grocery-dataset",
        "description": "Grocery store product dataset",
        "classes": ["product"],
        "annotation_format": "huggingface",
    },
    "cppe5": {
        "name": "cppe-5",
        "description": "PPE (Personal Protective Equipment) detection",
        "classes": ["Coverall", "Face_Shield", "Gloves", "Goggles", "Mask"],
        "annotation_format": "huggingface",
    },
}

# Default dataset to use
DEFAULT_DATASET = "sku110k"


# =============================================================================
# DATASET DOWNLOADER CLASS
# =============================================================================

class DatasetDownloader:
    """
    Class to handle dataset downloading from HuggingFace.
    
    Attributes:
        dataset_name: Name of the dataset to download.
        output_dir: Directory to save downloaded data.
        max_samples: Maximum number of samples to download (None for all).
    """
    
    def __init__(
        self,
        dataset_name: str = DEFAULT_DATASET,
        output_dir: Optional[Path] = None,
        max_samples: Optional[int] = None,
    ):
        """
        Initialize the dataset downloader.
        
        Args:
            dataset_name: Name or HuggingFace hub path of the dataset.
            output_dir: Directory to save the downloaded data.
            max_samples: Maximum samples to download (None for all).
        """
        self.dataset_name = dataset_name
        self.max_samples = max_samples
        
        # Set output directory
        if output_dir is None:
            paths = get_project_paths()
            self.output_dir = paths["dataset"] / "raw"
        else:
            self.output_dir = Path(output_dir)
        
        ensure_dir(self.output_dir)
        
        # Get dataset config
        self.dataset_config = self._get_dataset_config()
        
        logger.info(f"Dataset: {self.dataset_name}")
        logger.info(f"Output directory: {self.output_dir}")
    
    def _get_dataset_config(self) -> Dict:
        """
        Get dataset configuration.
        
        Returns:
            Dict: Dataset configuration dictionary.
        """
        if self.dataset_name in AVAILABLE_DATASETS:
            return AVAILABLE_DATASETS[self.dataset_name]
        else:
            # Assume it's a direct HuggingFace dataset path
            return {
                "name": self.dataset_name,
                "description": "Custom dataset",
                "classes": ["object"],
                "annotation_format": "huggingface",
            }
    
    def download(self) -> Dict:
        """
        Download the dataset from HuggingFace.
        
        Returns:
            Dict: Download statistics and metadata.
        """
        print_header("DOWNLOADING DATASET")
        
        logger.info(f"Loading dataset: {self.dataset_config['name']}")
        
        try:
            from datasets import load_dataset
            
            # Load dataset from HuggingFace
            dataset = load_dataset(
                self.dataset_config["name"],
                trust_remote_code=True,
            )
            
            logger.info(f"Dataset loaded successfully!")
            logger.info(f"Available splits: {list(dataset.keys())}")
            
            # Process and save each split
            stats = self._process_dataset(dataset)
            
            # Save metadata
            self._save_metadata(stats)
            
            return stats
            
        except Exception as e:
            logger.error(f"Failed to download dataset: {e}")
            logger.warning("Creating synthetic dataset for demonstration...")
            return self._create_synthetic_dataset()
    
    def _process_dataset(self, dataset) -> Dict:
        """
        Process and save the downloaded dataset.
        
        Args:
            dataset: HuggingFace dataset object.
            
        Returns:
            Dict: Processing statistics.
        """
        stats = {
            "total_images": 0,
            "total_annotations": 0,
            "splits": {},
            "classes": set(),
        }
        
        for split_name in dataset.keys():
            split_data = dataset[split_name]
            
            # Limit samples if specified
            if self.max_samples:
                split_data = split_data.select(
                    range(min(self.max_samples, len(split_data)))
                )
            
            logger.info(f"Processing {split_name}: {len(split_data)} samples")
            
            # Create split directory
            split_dir = self.output_dir / split_name
            images_dir = split_dir / "images"
            annotations_dir = split_dir / "annotations"
            ensure_dir(images_dir)
            ensure_dir(annotations_dir)
            
            split_stats = self._process_split(
                split_data, 
                images_dir, 
                annotations_dir,
                split_name
            )
            
            stats["splits"][split_name] = split_stats
            stats["total_images"] += split_stats["images"]
            stats["total_annotations"] += split_stats["annotations"]
            stats["classes"].update(split_stats["classes"])
        
        stats["classes"] = list(stats["classes"])
        
        return stats
    
    def _process_split(
        self, 
        split_data, 
        images_dir: Path,
        annotations_dir: Path,
        split_name: str
    ) -> Dict:
        """
        Process a single data split.
        
        Args:
            split_data: HuggingFace split data.
            images_dir: Directory to save images.
            annotations_dir: Directory to save annotations.
            split_name: Name of the split.
            
        Returns:
            Dict: Split statistics.
        """
        stats = {
            "images": 0,
            "annotations": 0,
            "classes": set(),
        }
        
        for idx, item in enumerate(tqdm(split_data, desc=f"Saving {split_name}")):
            try:
                # Extract image
                image = self._extract_image(item)
                if image is None:
                    continue
                
                # Save image
                img_filename = f"{split_name}_{idx:06d}.jpg"
                img_path = images_dir / img_filename
                
                if image.mode != 'RGB':
                    image = image.convert('RGB')
                image.save(img_path, 'JPEG', quality=95)
                
                # Extract and save annotations
                annotations = self._extract_annotations(item, image.size)
                ann_filename = f"{split_name}_{idx:06d}.json"
                ann_path = annotations_dir / ann_filename
                
                with open(ann_path, 'w') as f:
                    json.dump(annotations, f, indent=2)
                
                stats["images"] += 1
                stats["annotations"] += len(annotations.get("objects", []))
                
                for obj in annotations.get("objects", []):
                    stats["classes"].add(obj.get("class", "unknown"))
                    
            except Exception as e:
                logger.warning(f"Failed to process item {idx}: {e}")
                continue
        
        return stats
    
    def _extract_image(self, item: Dict) -> Optional[Image.Image]:
        """
        Extract image from dataset item.
        
        Args:
            item: Dataset item dictionary.
            
        Returns:
            PIL.Image or None if extraction fails.
        """
        # Try common image keys
        image_keys = ['image', 'img', 'photo', 'picture']
        
        for key in image_keys:
            if key in item:
                img = item[key]
                if isinstance(img, Image.Image):
                    return img
        
        return None
    
    def _extract_annotations(
        self, 
        item: Dict,
        image_size: Tuple[int, int]
    ) -> Dict:
        """
        Extract annotations from dataset item.
        
        Args:
            item: Dataset item dictionary.
            image_size: Image (width, height).
            
        Returns:
            Dict: Standardized annotation dictionary.
        """
        width, height = image_size
        
        annotations = {
            "image_width": width,
            "image_height": height,
            "objects": [],
        }
        
        # Try to extract bounding boxes from common formats
        
        # Format 1: objects dict with bbox and category
        if 'objects' in item:
            objects = item['objects']
            bboxes = objects.get('bbox', objects.get('bboxes', []))
            categories = objects.get('category', objects.get('categories', []))
            
            for i, bbox in enumerate(bboxes):
                category = categories[i] if i < len(categories) else 0
                annotations["objects"].append({
                    "class_id": category,
                    "class": f"class_{category}",
                    "bbox": list(bbox),
                    "bbox_format": "xyxy",
                })
        
        # Format 2: Direct bbox and labels keys
        elif 'bboxes' in item or 'bbox' in item:
            bboxes = item.get('bboxes', item.get('bbox', []))
            labels = item.get('labels', item.get('label', []))
            
            if not isinstance(labels, list):
                labels = [labels] * len(bboxes)
            
            for i, bbox in enumerate(bboxes):
                label = labels[i] if i < len(labels) else 0
                annotations["objects"].append({
                    "class_id": label,
                    "class": f"class_{label}",
                    "bbox": list(bbox),
                    "bbox_format": "xyxy",
                })
        
        return annotations
    
    def _create_synthetic_dataset(self) -> Dict:
        """
        Create a synthetic dataset for demonstration when download fails.
        
        Returns:
            Dict: Synthetic dataset statistics.
        """
        logger.info("Creating synthetic retail dataset for demonstration...")
        
        from PIL import ImageDraw
        import random
        
        # Classes for synthetic data
        classes = ["product_small", "product_medium", "product_large"]
        colors = {
            0: (255, 100, 100),  # Red
            1: (100, 255, 100),  # Green
            2: (100, 100, 255),  # Blue
        }
        
        stats = {
            "total_images": 0,
            "total_annotations": 0,
            "splits": {},
            "classes": classes,
            "synthetic": True,
        }
        
        for split_name, num_images in [("train", 80), ("test", 20)]:
            split_dir = self.output_dir / split_name
            images_dir = split_dir / "images"
            annotations_dir = split_dir / "annotations"
            ensure_dir(images_dir)
            ensure_dir(annotations_dir)
            
            split_stats = {"images": 0, "annotations": 0, "classes": list(classes)}
            
            for i in tqdm(range(num_images), desc=f"Creating {split_name}"):
                # Create image
                img_width, img_height = 640, 480
                img = Image.new('RGB', (img_width, img_height), color=(240, 240, 240))
                draw = ImageDraw.Draw(img)
                
                # Add random products
                annotations = {
                    "image_width": img_width,
                    "image_height": img_height,
                    "objects": [],
                }
                
                num_products = random.randint(2, 6)
                
                for _ in range(num_products):
                    class_id = random.randint(0, 2)
                    
                    # Size based on class
                    if class_id == 0:  # small
                        w = random.randint(30, 60)
                        h = random.randint(30, 60)
                    elif class_id == 1:  # medium
                        w = random.randint(80, 150)
                        h = random.randint(80, 150)
                    else:  # large
                        w = random.randint(180, 280)
                        h = random.randint(180, 280)
                    
                    x1 = random.randint(10, img_width - w - 10)
                    y1 = random.randint(10, img_height - h - 10)
                    x2 = x1 + w
                    y2 = y1 + h
                    
                    # Draw rectangle
                    draw.rectangle([x1, y1, x2, y2], fill=colors[class_id], outline='black')
                    
                    annotations["objects"].append({
                        "class_id": class_id,
                        "class": classes[class_id],
                        "bbox": [x1, y1, x2, y2],
                        "bbox_format": "xyxy",
                    })
                
                # Save image
                img_path = images_dir / f"{split_name}_{i:06d}.jpg"
                img.save(img_path, 'JPEG', quality=95)
                
                # Save annotations
                ann_path = annotations_dir / f"{split_name}_{i:06d}.json"
                with open(ann_path, 'w') as f:
                    json.dump(annotations, f, indent=2)
                
                split_stats["images"] += 1
                split_stats["annotations"] += len(annotations["objects"])
            
            stats["splits"][split_name] = split_stats
            stats["total_images"] += split_stats["images"]
            stats["total_annotations"] += split_stats["annotations"]
        
        # Save metadata
        self._save_metadata(stats)
        
        logger.info(f"Synthetic dataset created with {stats['total_images']} images")
        
        return stats
    
    def _save_metadata(self, stats: Dict) -> None:
        """
        Save dataset metadata to JSON file.
        
        Args:
            stats: Dataset statistics dictionary.
        """
        metadata_path = self.output_dir / "metadata.json"
        
        metadata = {
            "dataset_name": self.dataset_name,
            "description": self.dataset_config.get("description", ""),
            "classes": stats.get("classes", []),
            "statistics": {
                "total_images": stats.get("total_images", 0),
                "total_annotations": stats.get("total_annotations", 0),
                "splits": stats.get("splits", {}),
            },
            "synthetic": stats.get("synthetic", False),
        }
        
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Metadata saved to: {metadata_path}")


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
        description="Download retail object detection dataset from HuggingFace",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    parser.add_argument(
        "--dataset",
        type=str,
        default=DEFAULT_DATASET,
        choices=list(AVAILABLE_DATASETS.keys()) + ["custom"],
        help="Dataset to download",
    )
    
    parser.add_argument(
        "--custom-dataset",
        type=str,
        default=None,
        help="Custom HuggingFace dataset path (use with --dataset custom)",
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory for downloaded data",
    )
    
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of samples to download",
    )
    
    parser.add_argument(
        "--list-datasets",
        action="store_true",
        help="List available datasets and exit",
    )
    
    return parser.parse_args()


def list_datasets() -> None:
    """Print list of available datasets."""
    print_header("AVAILABLE DATASETS")
    
    for name, config in AVAILABLE_DATASETS.items():
        print(f"\n📦 {name}")
        print(f"   HuggingFace: {config['name']}")
        print(f"   Description: {config['description']}")
        print(f"   Classes: {config['classes']}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main entry point for dataset download."""
    setup_logger()
    
    args = parse_args()
    
    # List datasets if requested
    if args.list_datasets:
        list_datasets()
        return
    
    # Determine dataset name
    if args.dataset == "custom" and args.custom_dataset:
        dataset_name = args.custom_dataset
    else:
        dataset_name = args.dataset
    
    # Create downloader and run
    downloader = DatasetDownloader(
        dataset_name=dataset_name,
        output_dir=args.output,
        max_samples=args.max_samples,
    )
    
    stats = downloader.download()
    
    # Print summary
    print_header("DOWNLOAD COMPLETE")
    print(f"\n📊 Dataset Statistics:")
    print(f"   Total images: {stats['total_images']}")
    print(f"   Total annotations: {stats['total_annotations']}")
    print(f"   Classes: {stats.get('classes', [])}")
    print(f"\n📁 Data saved to: {downloader.output_dir}")


if __name__ == "__main__":
    main()
