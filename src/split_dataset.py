"""
Dataset Splitter for YOLOv8 Training
====================================
Split dataset into train and validation sets with stratified sampling.

This script handles:
    - Splitting images and labels 80:20 (train:val)
    - Stratified split to maintain class distribution
    - Generating updated data.yaml

Usage:
    python src/split_dataset.py
    python src/split_dataset.py --train-ratio 0.8
    python src/split_dataset.py --seed 42
"""

import os
import sys
import json
import shutil
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm
from loguru import logger
from sklearn.model_selection import train_test_split

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import (
    setup_logger,
    get_project_paths,
    ensure_dir,
    print_header,
    create_data_yaml,
    set_seed,
    get_image_files,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

# Default split ratio
DEFAULT_TRAIN_RATIO = 0.8

# Default random seed
DEFAULT_SEED = 42


# =============================================================================
# DATASET SPLITTER CLASS
# =============================================================================

class DatasetSplitter:
    """
    Split dataset into train and validation sets.
    
    Attributes:
        dataset_dir: Dataset directory containing images and labels.
        train_ratio: Ratio of data for training (default: 0.8).
        seed: Random seed for reproducibility.
        stratify: Whether to use stratified split.
    """
    
    def __init__(
        self,
        dataset_dir: Optional[Path] = None,
        train_ratio: float = DEFAULT_TRAIN_RATIO,
        seed: int = DEFAULT_SEED,
        stratify: bool = True,
    ):
        """
        Initialize the dataset splitter.
        
        Args:
            dataset_dir: Path to dataset directory.
            train_ratio: Ratio for train split (0-1).
            seed: Random seed for reproducibility.
            stratify: Use stratified split based on class distribution.
        """
        paths = get_project_paths()
        
        self.dataset_dir = Path(dataset_dir) if dataset_dir else paths["dataset"]
        self.train_ratio = train_ratio
        self.val_ratio = 1.0 - train_ratio
        self.seed = seed
        self.stratify = stratify
        
        # Paths
        self.images_dir = self.dataset_dir / "images"
        self.labels_dir = self.dataset_dir / "labels"
        
        # Statistics
        self.stats = {
            "total_images": 0,
            "train_images": 0,
            "val_images": 0,
            "class_distribution": defaultdict(lambda: {"train": 0, "val": 0}),
        }
        
        # Set seed
        set_seed(seed)
        
        logger.info(f"Dataset directory: {self.dataset_dir}")
        logger.info(f"Train ratio: {self.train_ratio:.0%}")
        logger.info(f"Validation ratio: {self.val_ratio:.0%}")
        logger.info(f"Stratified: {self.stratify}")
    
    def split(self) -> Dict:
        """
        Perform the train/val split.
        
        Returns:
            Dict: Split statistics.
        """
        print_header("SPLITTING DATASET")
        
        # Get all images from train folder (combine if necessary)
        all_images = self._collect_all_images()
        
        if not all_images:
            logger.error("No images found in dataset!")
            return self.stats
        
        logger.info(f"Found {len(all_images)} total images")
        self.stats["total_images"] = len(all_images)
        
        # Perform split
        if self.stratify:
            train_images, val_images = self._stratified_split(all_images)
        else:
            train_images, val_images = self._random_split(all_images)
        
        logger.info(f"Train: {len(train_images)} images")
        logger.info(f"Val: {len(val_images)} images")
        
        # Clear and recreate directories
        self._prepare_directories()
        
        # Move files
        self._move_files(train_images, "train")
        self._move_files(val_images, "val")
        
        # Update data.yaml
        self._update_data_yaml()
        
        # Print statistics
        self._print_stats()
        
        return self.stats
    
    def _collect_all_images(self) -> List[Path]:
        """
        Collect all images from the dataset.
        
        Returns:
            List[Path]: List of image paths.
        """
        all_images = []
        
        # Check for existing train/val structure
        train_images_dir = self.images_dir / "train"
        val_images_dir = self.images_dir / "val"
        
        # Collect from train
        if train_images_dir.exists():
            all_images.extend(get_image_files(train_images_dir))
        
        # Collect from val (if exists, we'll re-split)
        if val_images_dir.exists():
            all_images.extend(get_image_files(val_images_dir))
        
        # Also check root images directory
        root_images = get_image_files(self.images_dir)
        for img in root_images:
            if img.parent == self.images_dir:  # Only root level
                all_images.append(img)
        
        return all_images
    
    def _get_dominant_class(self, label_path: Path) -> int:
        """
        Get the dominant class in a label file.
        
        Args:
            label_path: Path to label file.
            
        Returns:
            int: Dominant class ID (for stratification).
        """
        if not label_path.exists():
            return 0
        
        class_counts = defaultdict(int)
        
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    class_id = int(parts[0])
                    class_counts[class_id] += 1
        
        if not class_counts:
            return 0
        
        # Return most common class
        return max(class_counts, key=class_counts.get)
    
    def _find_label_for_image(self, image_path: Path) -> Optional[Path]:
        """
        Find the corresponding label file for an image.
        
        Args:
            image_path: Path to image file.
            
        Returns:
            Path or None: Path to label file if found.
        """
        # Get relative structure
        rel_parent = image_path.parent.name
        label_filename = image_path.stem + ".txt"
        
        # Try corresponding labels directory
        label_dir = self.labels_dir / rel_parent
        label_path = label_dir / label_filename
        
        if label_path.exists():
            return label_path
        
        # Try root labels directory
        label_path = self.labels_dir / label_filename
        if label_path.exists():
            return label_path
        
        return None
    
    def _stratified_split(
        self, 
        images: List[Path]
    ) -> Tuple[List[Path], List[Path]]:
        """
        Perform stratified split based on class distribution.
        
        Args:
            images: List of image paths.
            
        Returns:
            Tuple[List[Path], List[Path]]: (train_images, val_images)
        """
        # Get class labels for stratification
        labels = []
        valid_images = []
        
        for img in images:
            label_path = self._find_label_for_image(img)
            if label_path is not None:
                dominant_class = self._get_dominant_class(label_path)
                labels.append(dominant_class)
                valid_images.append(img)
        
        if not valid_images:
            logger.warning("No valid image-label pairs found")
            return self._random_split(images)
        
        try:
            train_images, val_images = train_test_split(
                valid_images,
                train_size=self.train_ratio,
                random_state=self.seed,
                stratify=labels,
            )
        except ValueError as e:
            logger.warning(f"Stratified split failed: {e}")
            logger.warning("Falling back to random split")
            train_images, val_images = train_test_split(
                valid_images,
                train_size=self.train_ratio,
                random_state=self.seed,
            )
        
        return train_images, val_images
    
    def _random_split(
        self, 
        images: List[Path]
    ) -> Tuple[List[Path], List[Path]]:
        """
        Perform random split.
        
        Args:
            images: List of image paths.
            
        Returns:
            Tuple[List[Path], List[Path]]: (train_images, val_images)
        """
        train_images, val_images = train_test_split(
            images,
            train_size=self.train_ratio,
            random_state=self.seed,
        )
        
        return train_images, val_images
    
    def _prepare_directories(self) -> None:
        """Prepare output directories."""
        # Create fresh directories
        for split in ["train", "val"]:
            images_split = self.images_dir / split
            labels_split = self.labels_dir / split
            
            # Clear existing
            if images_split.exists():
                shutil.rmtree(images_split)
            if labels_split.exists():
                shutil.rmtree(labels_split)
            
            # Recreate
            ensure_dir(images_split)
            ensure_dir(labels_split)
    
    def _move_files(self, images: List[Path], split: str) -> None:
        """
        Move image and label files to split directory.
        
        Args:
            images: List of image paths.
            split: Split name ('train' or 'val').
        """
        dst_images_dir = self.images_dir / split
        dst_labels_dir = self.labels_dir / split
        
        for img_path in tqdm(images, desc=f"Moving {split}"):
            # Copy image
            dst_img = dst_images_dir / img_path.name
            
            if img_path.parent != dst_images_dir:
                shutil.copy(img_path, dst_img)
            
            # Find and copy label
            label_path = self._find_label_for_image(img_path)
            
            if label_path is not None:
                dst_label = dst_labels_dir / (img_path.stem + ".txt")
                
                if label_path.parent != dst_labels_dir:
                    shutil.copy(label_path, dst_label)
                
                # Update class distribution stats
                with open(label_path) as f:
                    for line in f:
                        parts = line.strip().split()
                        if parts:
                            class_id = int(parts[0])
                            self.stats["class_distribution"][class_id][split] += 1
            
            # Update count
            if split == "train":
                self.stats["train_images"] += 1
            else:
                self.stats["val_images"] += 1
    
    def _update_data_yaml(self) -> None:
        """Update or create data.yaml file."""
        # Read existing data.yaml to get class names
        data_yaml_path = self.dataset_dir / "data.yaml"
        
        if data_yaml_path.exists():
            import yaml
            with open(data_yaml_path) as f:
                config = yaml.safe_load(f)
                
            class_names = config.get("names", {})
            if isinstance(class_names, dict):
                class_names = [class_names[i] for i in sorted(class_names.keys())]
        else:
            # Default class names
            class_names = ["product_small", "product_medium", "product_large"]
        
        # Create updated data.yaml
        create_data_yaml(self.dataset_dir, class_names)
    
    def _print_stats(self) -> None:
        """Print split statistics."""
        print_header("SPLIT STATISTICS")
        
        print(f"\n📊 Dataset Split:")
        print(f"   Total images: {self.stats['total_images']}")
        print(f"   Train images: {self.stats['train_images']} "
              f"({self.stats['train_images']/max(1, self.stats['total_images'])*100:.1f}%)")
        print(f"   Val images: {self.stats['val_images']} "
              f"({self.stats['val_images']/max(1, self.stats['total_images'])*100:.1f}%)")
        
        if self.stats["class_distribution"]:
            print(f"\n📈 Class Distribution:")
            for class_id, counts in sorted(self.stats["class_distribution"].items()):
                total = counts["train"] + counts["val"]
                print(f"   Class {class_id}: {total} total "
                      f"(train: {counts['train']}, val: {counts['val']})")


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
        description="Split dataset into train and validation sets",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default=None,
        help="Path to dataset directory",
    )
    
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=DEFAULT_TRAIN_RATIO,
        help="Ratio of data for training (0-1)",
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for reproducibility",
    )
    
    parser.add_argument(
        "--no-stratify",
        action="store_true",
        help="Disable stratified split",
    )
    
    return parser.parse_args()


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main entry point for dataset splitting."""
    setup_logger()
    
    args = parse_args()
    
    # Create splitter
    splitter = DatasetSplitter(
        dataset_dir=args.dataset_dir,
        train_ratio=args.train_ratio,
        seed=args.seed,
        stratify=not args.no_stratify,
    )
    
    # Run split
    stats = splitter.split()
    
    print(f"\n✅ Split complete!")
    print(f"📁 Dataset: {splitter.dataset_dir}")


if __name__ == "__main__":
    main()
