"""
YOLOv8 Inference Script
=======================
Run inference on images using trained YOLOv8 model.

Features:
    - Single image prediction
    - Batch prediction on folder
    - Bounding box visualization with confidence scores
    - Save results to output folder
    - CLI argument support

Usage:
    python src/inference.py --source image.jpg
    python src/inference.py --source ./images/ --conf 0.5
    python src/inference.py --source webcam --model best.pt
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import cv2
import yaml
import numpy as np
from loguru import logger
from ultralytics import YOLO

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import (
    setup_logger,
    get_project_paths,
    ensure_dir,
    print_header,
    get_device,
    get_timestamp,
    get_image_files,
    yolo_to_xyxy,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

# Default inference configuration
DEFAULT_CONFIG = {
    "conf": 0.25,
    "iou": 0.45,
    "imgsz": 640,
    "max_det": 100,
}

# Visualization settings
VIZ_CONFIG = {
    "font": cv2.FONT_HERSHEY_SIMPLEX,
    "font_scale": 0.6,
    "font_thickness": 2,
    "box_thickness": 2,
    "text_bg_alpha": 0.7,
}

# Class colors (BGR for OpenCV)
CLASS_COLORS = [
    (255, 100, 100),   # Blue-ish - class 0
    (100, 255, 100),   # Green-ish - class 1
    (100, 100, 255),   # Red-ish - class 2
    (255, 255, 100),   # Cyan - class 3
    (255, 100, 255),   # Magenta - class 4
    (100, 255, 255),   # Yellow - class 5
]


# =============================================================================
# INFERENCE ENGINE CLASS
# =============================================================================

class InferenceEngine:
    """
    YOLOv8 Inference Engine.
    
    Handles model loading, prediction, and result visualization.
    
    Attributes:
        model: YOLO model instance.
        config: Inference configuration.
        class_names: List of class names.
        output_dir: Directory to save results.
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        data_yaml: Optional[str] = None,
        output_dir: Optional[str] = None,
        config: Optional[Dict] = None,
    ):
        """
        Initialize the inference engine.
        
        Args:
            model_path: Path to trained model (.pt file).
            data_yaml: Path to data.yaml for class names.
            output_dir: Directory to save results.
            config: Inference configuration dictionary.
        """
        self.paths = get_project_paths()
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        
        # Model path
        if model_path:
            self.model_path = Path(model_path)
        else:
            self.model_path = self.paths["root"] / "best.pt"
        
        # Output directory
        if output_dir:
            self.output_dir = Path(output_dir)
        else:
            self.output_dir = self.paths["output"]
        
        ensure_dir(self.output_dir)
        
        # Load class names
        self.class_names = self._load_class_names(data_yaml)
        
        # Load model
        self.model = self._load_model()
        
        logger.info(f"Model: {self.model_path}")
        logger.info(f"Classes: {self.class_names}")
        logger.info(f"Output: {self.output_dir}")
    
    def _load_class_names(self, data_yaml: Optional[str] = None) -> List[str]:
        """
        Load class names from data.yaml or model.
        
        Args:
            data_yaml: Optional path to data.yaml.
            
        Returns:
            List[str]: List of class names.
        """
        # Try data.yaml
        if data_yaml:
            yaml_path = Path(data_yaml)
        else:
            yaml_path = self.paths["data_yaml"]
        
        if yaml_path.exists():
            with open(yaml_path) as f:
                data_config = yaml.safe_load(f)
            
            names = data_config.get("names", {})
            
            if isinstance(names, dict):
                return [names[i] for i in sorted(names.keys())]
            elif isinstance(names, list):
                return names
        
        # Default names
        return ["product_small", "product_medium", "product_large"]
    
    def _load_model(self) -> YOLO:
        """
        Load the YOLO model.
        
        Returns:
            YOLO: Loaded model instance.
        """
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        logger.info(f"Loading model: {self.model_path}")
        model = YOLO(str(self.model_path))
        
        return model
    
    def predict(
        self,
        source: str,
        save: bool = True,
        show: bool = False,
    ) -> List[Dict]:
        """
        Run prediction on source.
        
        Args:
            source: Path to image, folder, or 'webcam'.
            save: Save results to output directory.
            show: Display results in window.
            
        Returns:
            List[Dict]: List of detection results.
        """
        source_path = Path(source) if source != "webcam" else None
        
        if source == "webcam":
            return self._predict_webcam(save)
        elif source_path.is_file():
            return [self._predict_image(source_path, save, show)]
        elif source_path.is_dir():
            return self._predict_folder(source_path, save)
        else:
            raise ValueError(f"Invalid source: {source}")
    
    def _predict_image(
        self,
        image_path: Path,
        save: bool = True,
        show: bool = False,
    ) -> Dict:
        """
        Run prediction on a single image.
        
        Args:
            image_path: Path to image file.
            save: Save result to output directory.
            show: Display result in window.
            
        Returns:
            Dict: Detection results.
        """
        logger.info(f"Processing: {image_path}")
        
        # Read image
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Failed to read image: {image_path}")
        
        # Run inference
        results = self.model.predict(
            source=image,
            conf=self.config["conf"],
            iou=self.config["iou"],
            imgsz=self.config["imgsz"],
            max_det=self.config["max_det"],
            device=get_device(),
            verbose=False,
        )
        
        # Parse results
        detections = self._parse_results(results[0])
        
        # Log detections
        logger.info(f"Detected {len(detections)} objects")
        for i, det in enumerate(detections, 1):
            logger.info(f"  {i}. {det['class_name']}: {det['confidence']:.2f}")
        
        # Visualize
        result_image = self._draw_detections(image, detections)
        
        # Save
        if save:
            output_path = self.output_dir / f"result_{image_path.stem}_{get_timestamp()}.jpg"
            cv2.imwrite(str(output_path), result_image)
            logger.info(f"Saved: {output_path}")
        
        # Show
        if show:
            self._show_image(result_image, f"Detection - {image_path.name}")
        
        return {
            "image": str(image_path),
            "detections": detections,
            "num_objects": len(detections),
        }
    
    def _predict_folder(
        self,
        folder_path: Path,
        save: bool = True,
    ) -> List[Dict]:
        """
        Run prediction on all images in a folder.
        
        Args:
            folder_path: Path to folder.
            save: Save results to output directory.
            
        Returns:
            List[Dict]: List of detection results.
        """
        logger.info(f"Processing folder: {folder_path}")
        
        image_files = get_image_files(folder_path)
        logger.info(f"Found {len(image_files)} images")
        
        results = []
        
        for image_path in image_files:
            try:
                result = self._predict_image(image_path, save=save, show=False)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to process {image_path}: {e}")
        
        # Summary
        total_detections = sum(r["num_objects"] for r in results)
        logger.info(f"Total: {len(results)} images, {total_detections} detections")
        
        return results
    
    def _predict_webcam(self, save: bool = False) -> List[Dict]:
        """
        Run real-time prediction using webcam.
        
        Args:
            save: Save screenshots when 's' is pressed.
            
        Returns:
            List[Dict]: Empty list (webcam mode).
        """
        import time
        
        logger.info("Starting webcam detection...")
        logger.info("Press 'q' to quit, 's' to save screenshot")
        
        # Use AVFoundation backend for macOS
        cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
        
        if not cap.isOpened():
            # Fallback to default backend
            logger.warning("AVFoundation failed, trying default backend...")
            cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            raise RuntimeError("Failed to open webcam. Please check camera permissions in System Preferences > Privacy & Security > Camera")
        
        # Set resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        # Wait for camera to initialize (important for macOS)
        logger.info("Initializing camera...")
        time.sleep(1.0)
        
        # Warm up - discard first few frames
        for _ in range(5):
            cap.read()
        
        frame_count = 0
        retry_count = 0
        max_retries = 10
        
        while True:
            ret, frame = cap.read()
            
            if not ret or frame is None:
                retry_count += 1
                if retry_count > max_retries:
                    logger.error("Failed to read frame after multiple retries")
                    break
                logger.warning(f"Frame read failed, retrying... ({retry_count}/{max_retries})")
                time.sleep(0.1)
                continue
            
            retry_count = 0  # Reset on successful read
            
            # Run inference
            results = self.model.predict(
                source=frame,
                conf=self.config["conf"],
                iou=self.config["iou"],
                imgsz=self.config["imgsz"],
                max_det=self.config["max_det"],
                device=get_device(),
                verbose=False,
            )
            
            # Parse and draw
            detections = self._parse_results(results[0])
            result_frame = self._draw_detections(frame, detections)
            
            # Add info overlay
            info_text = f"Frame: {frame_count} | Products: {len(detections)}"
            cv2.putText(
                result_frame,
                info_text,
                (10, result_frame.shape[0] - 20),
                VIZ_CONFIG["font"],
                0.7,
                (0, 255, 0),
                2,
            )
            
            # Add detection summary per class
            class_counts = {}
            for det in detections:
                name = det['class_name']
                class_counts[name] = class_counts.get(name, 0) + 1
            
            y_offset = 60
            for class_name, count in class_counts.items():
                cv2.putText(
                    result_frame,
                    f"{class_name}: {count}",
                    (10, y_offset),
                    VIZ_CONFIG["font"],
                    0.6,
                    (255, 255, 0),
                    2,
                )
                y_offset += 25
            
            # Show
            cv2.imshow("YOLOv8 Product Detection - Webcam", result_frame)
            
            # Handle keys
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:
                break
            elif key == ord('s') and save:
                screenshot_path = self.output_dir / f"webcam_{get_timestamp()}.jpg"
                cv2.imwrite(str(screenshot_path), result_frame)
                logger.info(f"Screenshot saved: {screenshot_path}")
            
            frame_count += 1
        
        cap.release()
        cv2.destroyAllWindows()
        
        logger.info("Webcam detection stopped")
        
        return []
    
    def _parse_results(self, result) -> List[Dict]:
        """
        Parse YOLO prediction results.
        
        Args:
            result: YOLO result object.
            
        Returns:
            List[Dict]: List of detection dictionaries.
        """
        detections = []
        
        boxes = result.boxes
        
        if boxes is None:
            return detections
        
        for i in range(len(boxes)):
            # Get bounding box
            bbox = boxes.xyxy[i].cpu().numpy()
            
            # Get confidence
            confidence = float(boxes.conf[i].cpu().numpy())
            
            # Get class
            class_id = int(boxes.cls[i].cpu().numpy())
            class_name = result.names.get(class_id, f"class_{class_id}")
            
            detections.append({
                "class_id": class_id,
                "class_name": class_name,
                "confidence": confidence,
                "bbox": {
                    "x1": float(bbox[0]),
                    "y1": float(bbox[1]),
                    "x2": float(bbox[2]),
                    "y2": float(bbox[3]),
                },
            })
        
        return detections
    
    def _draw_detections(
        self,
        image: np.ndarray,
        detections: List[Dict],
    ) -> np.ndarray:
        """
        Draw detection results on image.
        
        Args:
            image: Input image (BGR).
            detections: List of detection dictionaries.
            
        Returns:
            np.ndarray: Image with drawn detections.
        """
        result = image.copy()
        
        for det in detections:
            # Get color
            color = CLASS_COLORS[det["class_id"] % len(CLASS_COLORS)]
            
            # Get bbox
            bbox = det["bbox"]
            x1, y1 = int(bbox["x1"]), int(bbox["y1"])
            x2, y2 = int(bbox["x2"]), int(bbox["y2"])
            
            # Draw box
            cv2.rectangle(
                result,
                (x1, y1),
                (x2, y2),
                color,
                VIZ_CONFIG["box_thickness"],
            )
            
            # Prepare label
            label = f"{det['class_name']}: {det['confidence']:.2f}"
            
            # Get text size
            (text_width, text_height), baseline = cv2.getTextSize(
                label,
                VIZ_CONFIG["font"],
                VIZ_CONFIG["font_scale"],
                VIZ_CONFIG["font_thickness"],
            )
            
            # Draw label background
            text_y = y1 - 10 if y1 - 10 > text_height else y1 + text_height + 10
            
            overlay = result.copy()
            cv2.rectangle(
                overlay,
                (x1, text_y - text_height - 5),
                (x1 + text_width + 10, text_y + 5),
                color,
                -1,
            )
            cv2.addWeighted(
                overlay,
                VIZ_CONFIG["text_bg_alpha"],
                result,
                1 - VIZ_CONFIG["text_bg_alpha"],
                0,
                result,
            )
            
            # Draw label text
            cv2.putText(
                result,
                label,
                (x1 + 5, text_y),
                VIZ_CONFIG["font"],
                VIZ_CONFIG["font_scale"],
                (255, 255, 255),
                VIZ_CONFIG["font_thickness"],
            )
        
        # Draw summary
        cv2.putText(
            result,
            f"Detected: {len(detections)} objects",
            (10, 30),
            VIZ_CONFIG["font"],
            0.8,
            (0, 255, 0),
            2,
        )
        
        return result
    
    def _show_image(self, image: np.ndarray, title: str) -> None:
        """
        Display image in window.
        
        Args:
            image: Image to display.
            title: Window title.
        """
        cv2.imshow(title, image)
        logger.info("Press any key to close window...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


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
        description="Run YOLOv8 inference on images",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Path to image, folder of images, or 'webcam'",
    )
    
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to trained model (.pt file)",
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory for results",
    )
    
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONFIG["conf"],
        help="Confidence threshold",
    )
    
    parser.add_argument(
        "--iou",
        type=float,
        default=DEFAULT_CONFIG["iou"],
        help="IOU threshold for NMS",
    )
    
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_CONFIG["imgsz"],
        help="Inference image size",
    )
    
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display results in window",
    )
    
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save results to file",
    )
    
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to data.yaml for class names",
    )
    
    return parser.parse_args()


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main entry point for inference."""
    setup_logger()
    
    args = parse_args()
    
    print_header("YOLOV8 INFERENCE")
    
    config = {
        "conf": args.conf,
        "iou": args.iou,
        "imgsz": args.imgsz,
    }
    
    # Create engine
    engine = InferenceEngine(
        model_path=args.model,
        data_yaml=args.data,
        output_dir=args.output,
        config=config,
    )
    
    # Run prediction
    results = engine.predict(
        source=args.source,
        save=not args.no_save,
        show=args.show,
    )
    
    # Print summary
    if results:
        print_header("INFERENCE SUMMARY")
        print(f"\n📊 Results:")
        print(f"   Images processed: {len(results)}")
        print(f"   Total detections: {sum(r['num_objects'] for r in results)}")
        
        if not args.no_save:
            print(f"\n📁 Results saved to: {engine.output_dir}")
    
    print(f"\n✅ Inference complete!")


if __name__ == "__main__":
    main()
