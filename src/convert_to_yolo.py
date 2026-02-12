"""
Convert Annotations to YOLO Format
==================================
Convert various annotation formats (COCO, Pascal VOC, JSON) to YOLO format.

YOLO format: class_id x_center y_center width height (normalized 0-1)

This script handles:
    - COCO JSON format
    - Pascal VOC XML format  
    - Custom JSON format from download_dataset.py
    - Filtering to specific classes (3 classes for products)

Usage:
    python src/convert_to_yolo.py
    python src/convert_to_yolo.py --input ./dataset/raw --output ./dataset
    python src/convert_to_yolo.py --classes product_small product_medium product_large
"""

import os
import sys
import json
import shutil
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET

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
    xyxy_to_yolo,
    xywh_to_yolo,
    create_data_yaml,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

# Default classes to filter (3 product classes)
DEFAULT_CLASSES = ["product_small", "product_medium", "product_large"]

# Supported annotation formats
SUPPORTED_FORMATS = ["json", "coco", "voc", "yolo"]


# =============================================================================
# ANNOTATION CONVERTER CLASS
# =============================================================================

class AnnotationConverter:
    """
    Convert annotations from various formats to YOLO format.
    
    Attributes:
        input_dir: Directory containing raw data.
        output_dir: Directory for YOLO-formatted output.
        classes: List of class names to include.
        class_mapping: Mapping from original class to new class ID.
    """
    
    def __init__(
        self,
        input_dir: Optional[Path] = None,
        output_dir: Optional[Path] = None,
        classes: Optional[List[str]] = None,
        filter_classes: bool = True,
    ):
        """
        Initialize the annotation converter.
        
        Args:
            input_dir: Directory containing raw downloaded data.
            output_dir: Directory for YOLO-formatted output.
            classes: List of class names to use.
            filter_classes: Whether to filter to specified classes only.
        """
        paths = get_project_paths()
        
        self.input_dir = Path(input_dir) if input_dir else paths["dataset"] / "raw"
        self.output_dir = Path(output_dir) if output_dir else paths["dataset"]
        self.classes = classes if classes else DEFAULT_CLASSES
        self.filter_classes = filter_classes
        
        # Create class mapping
        self.class_to_id = {cls: idx for idx, cls in enumerate(self.classes)}
        
        # Statistics
        self.stats = {
            "images_processed": 0,
            "images_skipped": 0,
            "annotations_total": 0,
            "annotations_filtered": 0,
            "class_distribution": {cls: 0 for cls in self.classes},
        }
        
        logger.info(f"Input directory: {self.input_dir}")
        logger.info(f"Output directory: {self.output_dir}")
        logger.info(f"Classes: {self.classes}")
    
    def convert(self) -> Dict:
        """
        Convert all annotations to YOLO format.
        
        Returns:
            Dict: Conversion statistics.
        """
        print_header("CONVERTING TO YOLO FORMAT")
        
        # Detect annotation format
        ann_format = self._detect_format()
        logger.info(f"Detected format: {ann_format}")
        
        # Process based on format
        if ann_format == "json":
            self._convert_json_format()
        elif ann_format == "coco":
            self._convert_coco_format()
        elif ann_format == "voc":
            self._convert_voc_format()
        else:
            logger.error(f"Unsupported annotation format: {ann_format}")
            return self.stats
        
        # Create data.yaml
        create_data_yaml(self.output_dir, self.classes)
        
        # Print statistics
        self._print_stats()
        
        return self.stats
    
    def _detect_format(self) -> str:
        """
        Detect the annotation format in the input directory.
        
        Returns:
            str: Detected format name.
        """
        # Check for JSON files (custom format from download_dataset.py)
        json_files = list(self.input_dir.rglob("*.json"))
        
        # Check for COCO format (single JSON file with annotations key)
        for jf in json_files:
            try:
                with open(jf) as f:
                    data = json.load(f)
                    if "annotations" in data and "images" in data:
                        return "coco"
            except:
                continue
        
        # Check for individual JSON annotation files
        if json_files:
            return "json"
        
        # Check for Pascal VOC XML files
        xml_files = list(self.input_dir.rglob("*.xml"))
        if xml_files:
            return "voc"
        
        # Check for existing YOLO txt files
        txt_files = list(self.input_dir.rglob("*.txt"))
        if txt_files:
            return "yolo"
        
        return "unknown"
    
    def _convert_json_format(self) -> None:
        """
        Convert custom JSON format (from download_dataset.py) to YOLO.
        """
        logger.info("Converting JSON format annotations...")
        
        # Find all splits (train, test, val, etc.)
        for split_dir in self.input_dir.iterdir():
            if not split_dir.is_dir():
                continue
            
            split_name = split_dir.name
            images_dir = split_dir / "images"
            annotations_dir = split_dir / "annotations"
            
            if not images_dir.exists() or not annotations_dir.exists():
                continue
            
            logger.info(f"Processing split: {split_name}")
            
            # Prepare output directories
            # Note: We'll combine train/test into train and create val from split_dataset.py
            # For now, map test -> val for basic setup
            output_split = "val" if split_name == "test" else split_name
            
            out_images_dir = self.output_dir / "images" / output_split
            out_labels_dir = self.output_dir / "labels" / output_split
            ensure_dir(out_images_dir)
            ensure_dir(out_labels_dir)
            
            # Process each annotation
            ann_files = sorted(annotations_dir.glob("*.json"))
            
            for ann_file in tqdm(ann_files, desc=f"Converting {split_name}"):
                self._process_json_annotation(
                    ann_file, 
                    images_dir, 
                    out_images_dir, 
                    out_labels_dir
                )
    
    def _process_json_annotation(
        self,
        ann_file: Path,
        src_images_dir: Path,
        dst_images_dir: Path,
        dst_labels_dir: Path,
    ) -> None:
        """
        Process a single JSON annotation file.
        
        Args:
            ann_file: Path to annotation JSON file.
            src_images_dir: Source images directory.
            dst_images_dir: Destination images directory.
            dst_labels_dir: Destination labels directory.
        """
        try:
            # Load annotation
            with open(ann_file) as f:
                annotation = json.load(f)
            
            # Find corresponding image
            img_stem = ann_file.stem
            img_path = None
            
            for ext in ['.jpg', '.jpeg', '.png']:
                candidate = src_images_dir / f"{img_stem}{ext}"
                if candidate.exists():
                    img_path = candidate
                    break
            
            if img_path is None:
                self.stats["images_skipped"] += 1
                return
            
            # Get image dimensions
            img_width = annotation.get("image_width")
            img_height = annotation.get("image_height")
            
            if not img_width or not img_height:
                with Image.open(img_path) as img:
                    img_width, img_height = img.size
            
            # Convert annotations to YOLO format
            yolo_annotations = []
            
            for obj in annotation.get("objects", []):
                # Get class
                class_name = obj.get("class", f"class_{obj.get('class_id', 0)}")
                
                # Map to our classes or infer from bbox size
                class_id = self._map_class(obj, img_width, img_height)
                
                if class_id is None:
                    self.stats["annotations_filtered"] += 1
                    continue
                
                # Get bbox
                bbox = obj.get("bbox", [])
                bbox_format = obj.get("bbox_format", "xyxy")
                
                if len(bbox) < 4:
                    continue
                
                # Convert to YOLO format
                if bbox_format == "xyxy":
                    yolo_bbox = xyxy_to_yolo(tuple(bbox), img_width, img_height)
                elif bbox_format in ["xywh", "coco"]:
                    yolo_bbox = xywh_to_yolo(tuple(bbox), img_width, img_height)
                else:
                    yolo_bbox = xyxy_to_yolo(tuple(bbox), img_width, img_height)
                
                yolo_annotations.append((class_id, *yolo_bbox))
                self.stats["annotations_total"] += 1
                self.stats["class_distribution"][self.classes[class_id]] += 1
            
            # Skip images with no valid annotations
            if not yolo_annotations:
                self.stats["images_skipped"] += 1
                return
            
            # Copy image
            dst_img_path = dst_images_dir / img_path.name
            shutil.copy(img_path, dst_img_path)
            
            # Write YOLO label file
            label_filename = img_path.stem + ".txt"
            label_path = dst_labels_dir / label_filename
            
            with open(label_path, 'w') as f:
                for ann in yolo_annotations:
                    class_id, x_c, y_c, w, h = ann
                    f.write(f"{class_id} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}\n")
            
            self.stats["images_processed"] += 1
            
        except Exception as e:
            logger.warning(f"Error processing {ann_file}: {e}")
            self.stats["images_skipped"] += 1
    
    def _map_class(
        self, 
        obj: Dict, 
        img_width: int, 
        img_height: int
    ) -> Optional[int]:
        """
        Map object to one of our target classes.
        
        For product detection, we classify by size:
            - product_small: bbox area < 1% of image
            - product_medium: bbox area 1-5% of image
            - product_large: bbox area > 5% of image
        
        Args:
            obj: Object annotation dictionary.
            img_width: Image width.
            img_height: Image height.
            
        Returns:
            int or None: Class ID or None if filtered out.
        """
        # Check if class name matches directly
        class_name = obj.get("class", "")
        
        if class_name in self.class_to_id:
            return self.class_to_id[class_name]
        
        # Otherwise, classify by bbox size
        bbox = obj.get("bbox", [])
        
        if len(bbox) < 4:
            return None
        
        bbox_format = obj.get("bbox_format", "xyxy")
        
        # Calculate bbox area
        if bbox_format == "xyxy":
            x1, y1, x2, y2 = bbox
            bbox_width = x2 - x1
            bbox_height = y2 - y1
        else:
            x, y, bbox_width, bbox_height = bbox
        
        # Normalize area
        img_area = img_width * img_height
        bbox_area = bbox_width * bbox_height
        area_ratio = bbox_area / img_area if img_area > 0 else 0
        
        # Classify by size
        if area_ratio < 0.01:
            return 0  # product_small
        elif area_ratio < 0.05:
            return 1  # product_medium
        else:
            return 2  # product_large
    
    def _convert_coco_format(self) -> None:
        """
        Convert COCO JSON format to YOLO.
        """
        logger.info("Converting COCO format annotations...")
        
        # Find COCO annotation files
        coco_files = []
        for jf in self.input_dir.rglob("*.json"):
            try:
                with open(jf) as f:
                    data = json.load(f)
                    if "annotations" in data and "images" in data:
                        coco_files.append((jf, data))
            except:
                continue
        
        if not coco_files:
            logger.warning("No COCO format files found")
            return
        
        for coco_path, coco_data in coco_files:
            logger.info(f"Processing: {coco_path}")
            self._process_coco_data(coco_data, coco_path.parent)
    
    def _process_coco_data(self, coco_data: Dict, base_dir: Path) -> None:
        """
        Process COCO format data.
        
        Args:
            coco_data: COCO format dictionary.
            base_dir: Base directory for images.
        """
        # Build image ID to filename mapping
        images_map = {}
        for img in coco_data.get("images", []):
            images_map[img["id"]] = {
                "file_name": img["file_name"],
                "width": img["width"],
                "height": img["height"],
            }
        
        # Build category mapping
        categories_map = {}
        for cat in coco_data.get("categories", []):
            categories_map[cat["id"]] = cat["name"]
        
        # Group annotations by image
        image_annotations = {}
        for ann in coco_data.get("annotations", []):
            img_id = ann["image_id"]
            if img_id not in image_annotations:
                image_annotations[img_id] = []
            image_annotations[img_id].append(ann)
        
        # Output directories
        out_images_dir = self.output_dir / "images" / "train"
        out_labels_dir = self.output_dir / "labels" / "train"
        ensure_dir(out_images_dir)
        ensure_dir(out_labels_dir)
        
        # Process each image
        for img_id, img_info in tqdm(images_map.items(), desc="Converting COCO"):
            file_name = img_info["file_name"]
            img_width = img_info["width"]
            img_height = img_info["height"]
            
            # Find image file
            img_path = base_dir / file_name
            if not img_path.exists():
                img_path = base_dir / "images" / file_name
            
            if not img_path.exists():
                self.stats["images_skipped"] += 1
                continue
            
            # Convert annotations
            yolo_annotations = []
            
            for ann in image_annotations.get(img_id, []):
                # COCO bbox is [x, y, width, height]
                bbox = ann["bbox"]
                category_id = ann["category_id"]
                
                # Map class
                obj = {
                    "class": categories_map.get(category_id, "unknown"),
                    "class_id": category_id,
                    "bbox": bbox,
                    "bbox_format": "xywh",
                }
                class_id = self._map_class(obj, img_width, img_height)
                
                if class_id is None:
                    self.stats["annotations_filtered"] += 1
                    continue
                
                # Convert to YOLO
                yolo_bbox = xywh_to_yolo(tuple(bbox), img_width, img_height)
                yolo_annotations.append((class_id, *yolo_bbox))
                
                self.stats["annotations_total"] += 1
                self.stats["class_distribution"][self.classes[class_id]] += 1
            
            if not yolo_annotations:
                self.stats["images_skipped"] += 1
                continue
            
            # Copy image
            dst_img_path = out_images_dir / img_path.name
            shutil.copy(img_path, dst_img_path)
            
            # Write label
            label_path = out_labels_dir / f"{img_path.stem}.txt"
            with open(label_path, 'w') as f:
                for ann in yolo_annotations:
                    class_id, x_c, y_c, w, h = ann
                    f.write(f"{class_id} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}\n")
            
            self.stats["images_processed"] += 1
    
    def _convert_voc_format(self) -> None:
        """
        Convert Pascal VOC XML format to YOLO.
        """
        logger.info("Converting Pascal VOC format annotations...")
        
        # Find all XML files
        xml_files = list(self.input_dir.rglob("*.xml"))
        
        if not xml_files:
            logger.warning("No VOC format files found")
            return
        
        # Output directories
        out_images_dir = self.output_dir / "images" / "train"
        out_labels_dir = self.output_dir / "labels" / "train"
        ensure_dir(out_images_dir)
        ensure_dir(out_labels_dir)
        
        for xml_file in tqdm(xml_files, desc="Converting VOC"):
            self._process_voc_file(xml_file, out_images_dir, out_labels_dir)
    
    def _process_voc_file(
        self, 
        xml_file: Path, 
        out_images_dir: Path, 
        out_labels_dir: Path
    ) -> None:
        """
        Process a single Pascal VOC XML file.
        
        Args:
            xml_file: Path to XML annotation file.
            out_images_dir: Output images directory.
            out_labels_dir: Output labels directory.
        """
        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()
            
            # Get image dimensions
            size = root.find('size')
            img_width = int(size.find('width').text)
            img_height = int(size.find('height').text)
            
            # Get image filename
            filename = root.find('filename').text
            
            # Find image
            img_path = xml_file.parent / filename
            if not img_path.exists():
                img_path = xml_file.parent / "images" / filename
                if not img_path.exists():
                    img_path = xml_file.parent.parent / "images" / filename
            
            if not img_path.exists():
                self.stats["images_skipped"] += 1
                return
            
            # Convert annotations
            yolo_annotations = []
            
            for obj in root.findall('object'):
                class_name = obj.find('name').text
                
                bndbox = obj.find('bndbox')
                x1 = float(bndbox.find('xmin').text)
                y1 = float(bndbox.find('ymin').text)
                x2 = float(bndbox.find('xmax').text)
                y2 = float(bndbox.find('ymax').text)
                
                # Map class
                obj_dict = {
                    "class": class_name,
                    "bbox": [x1, y1, x2, y2],
                    "bbox_format": "xyxy",
                }
                class_id = self._map_class(obj_dict, img_width, img_height)
                
                if class_id is None:
                    self.stats["annotations_filtered"] += 1
                    continue
                
                # Convert to YOLO
                yolo_bbox = xyxy_to_yolo((x1, y1, x2, y2), img_width, img_height)
                yolo_annotations.append((class_id, *yolo_bbox))
                
                self.stats["annotations_total"] += 1
                self.stats["class_distribution"][self.classes[class_id]] += 1
            
            if not yolo_annotations:
                self.stats["images_skipped"] += 1
                return
            
            # Copy image
            dst_img_path = out_images_dir / img_path.name
            shutil.copy(img_path, dst_img_path)
            
            # Write label
            label_path = out_labels_dir / f"{img_path.stem}.txt"
            with open(label_path, 'w') as f:
                for ann in yolo_annotations:
                    class_id, x_c, y_c, w, h = ann
                    f.write(f"{class_id} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}\n")
            
            self.stats["images_processed"] += 1
            
        except Exception as e:
            logger.warning(f"Error processing {xml_file}: {e}")
            self.stats["images_skipped"] += 1
    
    def _print_stats(self) -> None:
        """Print conversion statistics."""
        print_header("CONVERSION STATISTICS")
        
        print(f"\n📊 Processing Statistics:")
        print(f"   Images processed: {self.stats['images_processed']}")
        print(f"   Images skipped: {self.stats['images_skipped']}")
        print(f"   Total annotations: {self.stats['annotations_total']}")
        print(f"   Filtered annotations: {self.stats['annotations_filtered']}")
        
        print(f"\n📈 Class Distribution:")
        for cls, count in self.stats['class_distribution'].items():
            print(f"   {cls}: {count}")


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
        description="Convert annotations to YOLO format",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Input directory with raw data",
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory for YOLO format data",
    )
    
    parser.add_argument(
        "--classes",
        type=str,
        nargs="+",
        default=DEFAULT_CLASSES,
        help="Class names to use",
    )
    
    parser.add_argument(
        "--no-filter",
        action="store_true",
        help="Don't filter classes (use all)",
    )
    
    return parser.parse_args()


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main entry point for annotation conversion."""
    setup_logger()
    
    args = parse_args()
    
    # Create converter
    converter = AnnotationConverter(
        input_dir=args.input,
        output_dir=args.output,
        classes=args.classes,
        filter_classes=not args.no_filter,
    )
    
    # Run conversion
    stats = converter.convert()
    
    print(f"\n✅ Conversion complete!")
    print(f"📁 Output saved to: {converter.output_dir}")


if __name__ == "__main__":
    main()
