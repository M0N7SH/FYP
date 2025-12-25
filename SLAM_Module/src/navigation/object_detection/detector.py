import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
from ultralytics import YOLO, YOLOE
import logging
from dataclasses import dataclass

@dataclass
class Detection:
    """Object detection result"""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    center_3d: Optional[np.ndarray] = None  # 3D position if available
    distance: Optional[float] = None

class ObjectDetector:
    """Object detection using YOLO for smart spectacles navigation"""
    
    def __init__(self, model_path: str = r'D:\College\FYP\FYP\yoloe-11s-seg.pt', confidence_threshold: float = 0.3):
        """
        Initialize object detector
        
        Args:
            model_path: Path to YOLO model
            confidence_threshold: Minimum confidence for detections
        """
        self.model = YOLOE(model_path)
        self.confidence_threshold = confidence_threshold
        
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Zero-shot prompts
        self.current_prompts = ["person", "chair", "bottle", "cup"]
        self._update_yoloe_classes(self.current_prompts)
        
        # Performance optimization
        self.frame_count = 0
        self.detection_interval = 1  # Run detection every 1 frame (increased frequency)
        self.last_detections = []
        
        # Distance calibration
        self.distance_calibration_factor = 1.0  # Global calibration factor
        self.calibration_samples = []  # Store calibration data
        
        # Navigation-relevant object classes (COCO dataset)
        self.navigation_classes = {
            0: 'person',
            1: 'bicycle', 
            2: 'car',
            3: 'motorcycle',
            5: 'bus',
            7: 'truck',
            9: 'traffic light',
            11: 'stop sign',
            12: 'parking meter',
            13: 'bench',
            15: 'cat',
            16: 'dog',
            24: 'handbag',
            25: 'umbrella',
            26: 'backpack',
            32: 'sports ball',
            39: 'bottle',
            41: 'cup',
            56: 'chair',
            57: 'couch',
            58: 'potted plant',
            59: 'bed',
            60: 'dining table',
            62: 'tv',
            63: 'laptop',
            64: 'mouse',
            65: 'remote',
            66: 'keyboard',
            67: 'cell phone',
            73: 'book',
            74: 'clock',
            75: 'vase',
            76: 'scissors',
            77: 'teddy bear',
            78: 'hair drier',
            79: 'toothbrush'
        }
        
        # Priority objects for navigation assistance
        self.priority_objects = {
            'person', 'car', 'bicycle', 'motorcycle', 'bus', 'truck', 
            'traffic light', 'stop sign', 'chair', 'bottle', 'cup'
        }
        
    def _update_yoloe_classes(self, prompts: List[str]):
        """Update YOLOE zero-shot classes"""
        try:
            self.model.set_classes(prompts, self.model.get_text_pe(prompts))
            # Update navigation classes mapping for display
            self.navigation_classes = {i: name for i, name in enumerate(prompts)}
            self.priority_objects = set(prompts)
            self.logger.info(f"YOLOE prompts updated: {prompts}")
        except Exception as e:
            self.logger.error(f"Failed to update YOLOE prompts: {e}")

    def update_target(self, target: str):
        """Update detection prompts to include the specific target"""
        if target not in self.current_prompts:
            # Keep a core set of useful objects plus the new target
            core_prompts = ["person", "chair", "bottle", "cup", "car"]
            if target not in core_prompts:
                new_prompts = core_prompts + [target]
            else:
                new_prompts = core_prompts
            
            self.current_prompts = new_prompts
            self._update_yoloe_classes(self.current_prompts)
        
    def detect_objects(self, frame: np.ndarray, camera_matrix: Optional[np.ndarray] = None) -> List[Detection]:
        """
        Detect objects in frame
        
        Args:
            frame: Input image
            camera_matrix: Camera intrinsic matrix for depth estimation
            
        Returns:
            List of detections
        """
        self.frame_count += 1
        
        # Throttling to save processing power
        if self.frame_count % self.detection_interval != 0:
            return self.last_detections

        # Run YOLO inference
        results = self.model(frame, conf=self.confidence_threshold, verbose=False)
        
        detections = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Extract detection data
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    
                    # Get class name
                    class_name = self.navigation_classes.get(class_id, f'class_{class_id}')
                    
                    # Estimate distance if camera matrix available
                    distance = None
                    if camera_matrix is not None:
                        distance = self._estimate_distance(x1, y1, x2, y2, class_name, camera_matrix)
                    
                    detection = Detection(
                        class_id=class_id,
                        class_name=class_name,
                        confidence=confidence,
                        bbox=(x1, y1, x2, y2),
                        distance=distance
                    )
                    
                    detections.append(detection)
        
        # Sort by priority and confidence
        detections = self._prioritize_detections(detections)
        
        self.last_detections = detections
        return detections
    
    def _estimate_distance(self, x1: int, y1: int, x2: int, y2: int, 
                          class_name: str, camera_matrix: np.ndarray) -> float:
        """
        Estimate distance to object using improved methods
        
        Args:
            x1, y1, x2, y2: Bounding box coordinates
            class_name: Object class name
            camera_matrix: Camera intrinsic matrix
            
        Returns:
            Estimated distance in meters
        """
        # More accurate real-world sizes with ranges (in meters)
        object_data = {
            'person': {
                'height': 1.7,      # Average height
                'width': 0.5,       # Average shoulder width
                'use_height': True  # Use height for distance estimation
            },
            'car': {
                'height': 1.5,      # Average car height
                'width': 1.8,       # Average car width
                'use_height': False # Use width for distance estimation
            },
            'bicycle': {
                'height': 1.1,      # Average bicycle height
                'width': 0.6,       # Average bicycle width
                'use_height': True
            },
            'chair': {
                'height': 0.9,      # Average chair height
                'width': 0.5,       # Average chair width
                'use_height': True
            },
            'bottle': {
                'height': 0.25,     # Average bottle height
                'width': 0.08,      # Average bottle width
                'use_height': True
            },
            'cup': {
                'height': 0.1,      # Average cup height
                'width': 0.08,      # Average cup width
                'use_height': True
            }
        }
        
        if class_name not in object_data:
            return None
            
        obj_data = object_data[class_name]
        
        # Calculate bounding box dimensions
        bbox_width = x2 - x1
        bbox_height = y2 - y1
        
        # Get focal lengths
        focal_length_x = camera_matrix[0, 0]
        focal_length_y = camera_matrix[1, 1]
        
        # Choose which dimension to use based on object type
        if obj_data['use_height']:
            # Use height for distance estimation (more accurate for people, bottles, etc.)
            real_size = obj_data['height']
            bbox_size = bbox_height
            focal_length = focal_length_y
        else:
            # Use width for distance estimation (better for cars, etc.)
            real_size = obj_data['width']
            bbox_size = bbox_width
            focal_length = focal_length_x
        
        # Improved distance estimation with calibration factor
        # The calibration factor accounts for the fact that bounding boxes
        # don't always tightly fit the object
        calibration_factors = {
            'person': 0.85,     # Person bounding boxes are usually larger than actual height
            'car': 0.9,         # Car bounding boxes are fairly accurate
            'bicycle': 0.8,     # Bicycle boxes can be loose
            'chair': 0.9,       # Chair boxes are usually good
            'bottle': 0.7,      # Bottle boxes often include background
            'cup': 0.7          # Cup boxes often include background
        }
        
        calibration_factor = calibration_factors.get(class_name, 0.8)
        
        # Calculate distance using pinhole camera model with calibration
        if bbox_size > 0:
            distance = (real_size * focal_length * calibration_factor) / bbox_size
            
            # Apply reasonable bounds (objects can't be too close or too far for this method)
            distance = max(0.3, min(distance, 20.0))  # Between 30cm and 20m
            
            # Additional refinement based on bounding box area
            bbox_area = bbox_width * bbox_height
            frame_area = camera_matrix[0, 2] * camera_matrix[1, 2] * 4  # Approximate frame area
            
            # If object takes up a large portion of the frame, it's likely closer
            area_ratio = bbox_area / frame_area
            if area_ratio > 0.3:  # Object takes up more than 30% of frame
                distance *= 0.8  # Reduce distance estimate
            elif area_ratio > 0.5:  # Object takes up more than 50% of frame
                distance *= 0.6  # Significantly reduce distance estimate
            
            # Apply global calibration factor
            distance = self.get_calibrated_distance(distance)
            
            return distance
        
        return None
    
    def _prioritize_detections(self, detections: List[Detection]) -> List[Detection]:
        """
        Prioritize detections based on navigation relevance
        
        Args:
            detections: List of detections
            
        Returns:
            Sorted list of detections
        """
        def priority_score(detection: Detection) -> float:
            score = detection.confidence
            
            # Boost priority objects
            if detection.class_name in self.priority_objects:
                score += 0.3
                
            # Boost closer objects
            if detection.distance is not None:
                # Closer objects get higher priority (inverse distance)
                distance_score = 1.0 / max(detection.distance, 0.1)
                score += min(distance_score * 0.2, 0.5)
            
            return score
        
        return sorted(detections, key=priority_score, reverse=True)
    
    def annotate_frame(self, frame: np.ndarray, detections: List[Detection]) -> np.ndarray:
        """
        Annotate frame with detection results
        
        Args:
            frame: Input image
            detections: List of detections
            
        Returns:
            Annotated image
        """
        annotated = frame.copy()
        
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox
            
            # Choose color based on priority
            if detection.class_name in self.priority_objects:
                color = (0, 255, 0)  # Green for priority objects
            else:
                color = (255, 0, 0)  # Blue for other objects
            
            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            # Prepare label text
            label = f"{detection.class_name}: {detection.confidence:.2f}"
            if detection.distance is not None:
                label += f" ({detection.distance:.1f}m)"
            
            # Draw label background
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(annotated, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), color, -1)
            
            # Draw label text
            cv2.putText(annotated, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return annotated
    
    def get_target_object(self, detections: List[Detection], 
                         target_class: str) -> Optional[Detection]:
        """
        Get the best detection of a specific object class
        
        Args:
            detections: List of detections
            target_class: Target object class name
            
        Returns:
            Best detection of target class or None
        """
        target_detections = [d for d in detections if d.class_name == target_class]
        
        if not target_detections:
            return None
            
        # Return the detection with highest confidence
        return max(target_detections, key=lambda d: d.confidence)
    
    def get_navigation_objects(self, detections: List[Detection]) -> List[Detection]:
        """
        Filter detections to only navigation-relevant objects
        
        Args:
            detections: List of all detections
            
        Returns:
            List of navigation-relevant detections
        """
        return [d for d in detections if d.class_name in self.priority_objects]
    
    def calibrate_distance(self, detection: Detection, actual_distance: float):
        """
        Calibrate distance estimation using known actual distance
        
        Args:
            detection: Detection object
            actual_distance: Actual measured distance in meters
        """
        if detection.distance and detection.distance > 0:
            # Calculate calibration factor for this sample
            calibration_factor = actual_distance / detection.distance
            
            # Store calibration sample
            self.calibration_samples.append({
                'object_type': detection.class_name,
                'estimated_distance': detection.distance,
                'actual_distance': actual_distance,
                'calibration_factor': calibration_factor,
                'bbox_area': (detection.bbox[2] - detection.bbox[0]) * (detection.bbox[3] - detection.bbox[1])
            })
            
            # Update global calibration factor (running average)
            if len(self.calibration_samples) > 0:
                recent_samples = self.calibration_samples[-10:]  # Use last 10 samples
                avg_factor = sum(s['calibration_factor'] for s in recent_samples) / len(recent_samples)
                
                # Smooth the calibration factor update
                self.distance_calibration_factor = (self.distance_calibration_factor * 0.7 + avg_factor * 0.3)
                
            print(f"Distance calibration updated: factor = {self.distance_calibration_factor:.3f}")
            print(f"Estimated: {detection.distance:.2f}m, Actual: {actual_distance:.2f}m")
    
    def get_calibrated_distance(self, raw_distance: float) -> float:
        """
        Apply calibration to raw distance estimate
        
        Args:
            raw_distance: Raw distance estimate
            
        Returns:
            Calibrated distance estimate
        """
        if raw_distance is None:
            return None
        
        return raw_distance * self.distance_calibration_factor
    
    def reset_calibration(self):
        """Reset distance calibration to default"""
        self.distance_calibration_factor = 1.0
        self.calibration_samples.clear()
        print("Distance calibration reset to default")