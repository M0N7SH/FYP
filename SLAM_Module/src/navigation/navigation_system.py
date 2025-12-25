import cv2
import numpy as np
from typing import Optional, Dict, List, Tuple
import logging
import time
from dataclasses import dataclass

from .slam.visual_slam import VisualSLAM, Pose
from .object_detection.detector import ObjectDetector, Detection
from .path_planning.planner import PathPlanner, NavigationGoal
from .guidance.voice_guidance import VoiceGuidance

@dataclass
class NavigationState:
    """Current navigation system state"""
    slam_pose: Optional[Pose]
    detections: List[Detection]
    current_goal: Optional[str]
    tracking_status: str
    map_points_count: int
    timestamp: float

class NavigationSystem:
    """Complete navigation system integrating SLAM, detection, planning, and guidance"""
    
    def __init__(self, camera_matrix: np.ndarray, dist_coeffs: np.ndarray, 
                 config: Optional[Dict] = None):
        """
        Initialize navigation system
        
        Args:
            camera_matrix: Camera intrinsic matrix
            dist_coeffs: Camera distortion coefficients
            config: Configuration dictionary
        """
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        
        # Load configuration - merge with defaults to ensure all keys exist
        self.config = self._default_config()
        if config:
            self.config.update(config)
        
        # Initialize subsystems
        self.slam = VisualSLAM(camera_matrix, dist_coeffs)
        self.detector = ObjectDetector(
            model_path=self.config.get('yolo_model', 'yolov8n.pt'),
            confidence_threshold=self.config.get('detection_confidence', 0.5)
        )
        self.planner = PathPlanner(
            safety_distance=self.config.get('safety_distance', 1.0)
        )
        self.voice_guidance = VoiceGuidance(
            voice_rate=self.config.get('voice_rate', 150),
            voice_volume=self.config.get('voice_volume', 0.9)
        )
        
        # System state
        self.current_state = NavigationState(
            slam_pose=None,
            detections=[],
            current_goal=None,
            tracking_status='INITIALIZING',
            map_points_count=0,
            timestamp=0
        )
        
        # Navigation mode
        self.navigation_mode = 'idle'  # 'idle', 'searching', 'navigating'
        self.target_object = None
        self.target_search_start_time = None  # Track when search started
        self.search_timeout = 15.0  # Timeout in seconds before giving up
        self.target_not_found_announced = False  # Prevent repeated announcements
        
        # Performance monitoring
        self.frame_count = 0
        self.processing_times = []
        
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        self.logger.info("Navigation system initialized")
        
    def _default_config(self) -> Dict:
        """Get default configuration"""
        return {
            'yolo_model': 'yolov8n.pt',
            'detection_confidence': 0.5,
            'safety_distance': 1.0,
            'voice_rate': 150,
            'voice_volume': 0.9,
            'max_detection_distance': 10.0,
            'path_update_interval': 0.5,  # seconds
            'guidance_update_interval': 2.0  # seconds
        }
    
    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, NavigationState]:
        """
        Process a single frame through the complete navigation pipeline
        
        Args:
            frame: Input video frame
            
        Returns:
            Tuple of (annotated frame, navigation state)
        """
        start_time = time.time()
        timestamp = cv2.getTickCount() / cv2.getTickFrequency()
        
        # 1. SLAM processing
        slam_pose, slam_frame = self.slam.process_frame(frame, timestamp)
        
        # 2. Object detection
        detections = self.detector.detect_objects(frame, self.camera_matrix)
        
        # 3. Update planner with current position and obstacles
        if slam_pose is not None:
            self.planner.update_position(slam_pose.position)
            self.planner.update_obstacles(detections)
        
        # 4. Navigation logic
        self._update_navigation_logic(detections, slam_pose)
        
        # 5. Path planning
        path = None
        if self.navigation_mode == 'navigating' and slam_pose is not None:
            path = self.planner.plan_path()
            
            # 6. Voice guidance
            if path:
                instruction = self.planner.get_navigation_instruction(path)
                self._update_voice_guidance(instruction, detections)
        
        # 7. Update system state
        self.current_state = NavigationState(
            slam_pose=slam_pose,
            detections=detections,
            current_goal=self.target_object,
            tracking_status='TRACKING' if slam_pose else 'LOST',
            map_points_count=len(self.slam.get_map_points()),
            timestamp=timestamp
        )
        
        # 8. Create annotated frame
        annotated_frame = self._create_annotated_frame(
            frame, slam_frame, detections, path, slam_pose
        )
        
        # Performance monitoring
        processing_time = time.time() - start_time
        self.processing_times.append(processing_time)
        if len(self.processing_times) > 100:
            self.processing_times.pop(0)
        
        self.frame_count += 1
        
        return annotated_frame, self.current_state
    
    def _update_navigation_logic(self, detections: List[Detection], pose: Optional[Pose]):
        """Update navigation logic based on current detections and pose"""
        
        # Check if we're searching for a specific object
        if self.navigation_mode == 'searching' and self.target_object:
            target_detection = self.detector.get_target_object(detections, self.target_object)
            
            if target_detection and target_detection.distance:
                # Found target object - start navigating
                self.logger.info(f"Target {self.target_object} found at {target_detection.distance:.1f}m")
                
                # Get detailed direction information
                direction_info = self._get_detailed_direction(target_detection)
                
                # Estimate 3D position based on detection position in frame
                # Use the relative position to estimate actual 3D coordinates
                target_distance = target_detection.distance
                angle_offset = direction_info['turn_angle'] * np.pi / 180  # Convert to radians
                
                target_position = np.array([
                    target_distance * np.sin(angle_offset),  # X offset based on angle
                    0,  # Assume ground level
                    target_distance * np.cos(angle_offset)   # Z distance
                ])
                
                if pose:
                    # Transform to world coordinates
                    target_position = pose.position + pose.rotation @ target_position
                
                self.planner.set_goal(self.target_object, target_position)
                self.navigation_mode = 'navigating'
                
                # Announce target found with detailed direction
                self._announce_target_found(target_detection, direction_info)
            else:
                # Target not found yet - check for timeout
                if self.target_search_start_time:
                    elapsed = time.time() - self.target_search_start_time
                    if elapsed > self.search_timeout and not self.target_not_found_announced:
                        # Timeout reached - announce target not found
                        self.logger.warning(f"Search timeout: {self.target_object} not found after {self.search_timeout}s")
                        self.voice_guidance.announce_status(
                            f"I couldn't find {self.target_object}. Try looking around or give a new command."
                        )
                        self.target_not_found_announced = True
                        # Stay in searching mode but user can issue new command
        
        # Provide navigation guidance if actively navigating
        elif self.navigation_mode == 'navigating' and self.target_object:
            target_detection = self.detector.get_target_object(detections, self.target_object)
            
            if target_detection:
                # Update navigation based on current target position
                direction_info = self._get_detailed_direction(target_detection)
                self._provide_navigation_guidance(target_detection, direction_info)
            else:
                # Target lost - switch back to searching
                self.logger.warning(f"Target {self.target_object} lost, switching to search mode")
                self.navigation_mode = 'searching'
                self.voice_guidance.announce_status(f"Lost sight of {self.target_object}. Searching again.")
        
        # Check for obstacles in navigation mode
        if self.navigation_mode == 'navigating':
            self._check_obstacles(detections)
    
    def _announce_target_found(self, detection: Detection, direction_info: Dict):
        """Announce target found with detailed direction"""
        distance = detection.distance
        horizontal_dir = direction_info['horizontal']
        
        if distance < 1.5:
            announcement = f"{detection.class_name} found very close, {horizontal_dir}"
        elif distance < 3.0:
            announcement = f"{detection.class_name} found {horizontal_dir}, {distance:.1f} meters away"
        else:
            announcement = f"{detection.class_name} detected in the distance, {horizontal_dir}"
        
        self.voice_guidance.announce_target_found(
            detection.class_name, horizontal_dir, distance
        )
    
    def _provide_navigation_guidance(self, detection: Detection, direction_info: Dict):
        """Provide step-by-step navigation guidance"""
        distance = detection.distance
        horizontal_dir = direction_info['horizontal']
        turn_angle = abs(direction_info['turn_angle'])
        
        # Generate navigation instruction based on distance and direction
        if distance < 1.0:
            # Very close - final approach
            if horizontal_dir == "straight ahead":
                instruction = f"Almost there! Move straight ahead to reach the {detection.class_name}"
            else:
                instruction = f"Almost there! Turn slightly {horizontal_dir.replace('straight ', '')} to reach the {detection.class_name}"
        
        elif distance < 2.0:
            # Close - precise navigation
            if horizontal_dir == "straight ahead":
                instruction = f"Good! Keep moving straight ahead. {detection.class_name} is {distance:.1f} meters away"
            elif turn_angle > 30:
                instruction = f"Turn {horizontal_dir.replace('far ', '')} to face the {detection.class_name}"
            else:
                instruction = f"Move {horizontal_dir} towards the {detection.class_name}"
        
        elif distance < 4.0:
            # Medium distance - general direction
            if horizontal_dir == "straight ahead":
                instruction = f"Move forward towards the {detection.class_name}, {distance:.1f} meters ahead"
            else:
                instruction = f"Turn {horizontal_dir.replace('straight ', '')} and move towards the {detection.class_name}"
        
        else:
            # Far distance - general guidance
            instruction = f"Head {horizontal_dir} to approach the {detection.class_name} in the distance"
        
        # Use the existing voice guidance system with throttling
        current_time = time.time()
        if not hasattr(self, '_last_navigation_guidance'):
            self._last_navigation_guidance = 0
        
        # Provide guidance every 2 seconds
        if current_time - self._last_navigation_guidance > 2.0:
            # Use the enhanced directional guidance with relative_x for clock face
            self.voice_guidance.announce_directional_guidance(
                horizontal_dir, distance, detection.class_name,
                relative_x=direction_info.get('relative_x')
            )
            self._last_navigation_guidance = current_time
    
    def _check_obstacles(self, detections: List[Detection]):
        """Check for obstacles and provide warnings"""
        dangerous_objects = ['person', 'car', 'bicycle', 'motorcycle']
        
        for detection in detections:
            if (detection.class_name in dangerous_objects and 
                detection.distance and detection.distance < 2.0):
                
                direction = self._get_object_direction(detection)
                self.voice_guidance.announce_obstacle(
                    detection.class_name, direction, detection.distance
                )
    
    def _get_object_direction(self, detection: Detection) -> str:
        """Get direction description for an object"""
        x1, y1, x2, y2 = detection.bbox
        center_x = (x1 + x2) / 2
        
        # Assume frame center is straight ahead
        frame_center = self.camera_matrix[0, 2]  # Principal point x
        frame_width = self.camera_matrix[0, 2] * 2  # Approximate frame width
        
        # Calculate relative position
        relative_x = (center_x - frame_center) / (frame_width / 2)
        
        if relative_x < -0.3:
            return "to your left"
        elif relative_x > 0.3:
            return "to your right"
        else:
            return "ahead"
    
    def _get_detailed_direction(self, detection: Detection) -> Dict[str, any]:
        """Get detailed directional information for navigation"""
        x1, y1, x2, y2 = detection.bbox
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        
        # Frame dimensions
        frame_center_x = self.camera_matrix[0, 2]
        frame_center_y = self.camera_matrix[1, 2]
        frame_width = frame_center_x * 2
        frame_height = frame_center_y * 2
        
        # Calculate relative positions (-1 to 1)
        relative_x = (center_x - frame_center_x) / (frame_width / 2)
        relative_y = (center_y - frame_center_y) / (frame_height / 2)
        
        # Determine horizontal direction
        if abs(relative_x) < 0.15:  # Within 15% of center
            horizontal_dir = "straight ahead"
            turn_angle = 0
        elif relative_x < -0.15:
            if relative_x < -0.6:
                horizontal_dir = "far left"
                turn_angle = -45
            else:
                horizontal_dir = "left"
                turn_angle = -20
        else:  # relative_x > 0.15
            if relative_x > 0.6:
                horizontal_dir = "far right"
                turn_angle = 45
            else:
                horizontal_dir = "right"
                turn_angle = 20
        
        # Determine vertical direction (for additional context)
        if relative_y < -0.3:
            vertical_dir = "above"
        elif relative_y > 0.3:
            vertical_dir = "below"
        else:
            vertical_dir = "level"
        
        return {
            'horizontal': horizontal_dir,
            'vertical': vertical_dir,
            'relative_x': relative_x,
            'relative_y': relative_y,
            'turn_angle': turn_angle,
            'distance': detection.distance
        }
    
    def _update_voice_guidance(self, instruction: Dict, detections: List[Detection]):
        """Update voice guidance based on navigation instruction"""
        current_time = time.time()
        
        # Throttle guidance updates
        if not hasattr(self, '_last_guidance_time'):
            self._last_guidance_time = 0
            
        if current_time - self._last_guidance_time > self.config['guidance_update_interval']:
            self.voice_guidance.announce_navigation(instruction)
            self._last_guidance_time = current_time
    
    def _create_annotated_frame(self, original_frame: np.ndarray, slam_frame: np.ndarray,
                              detections: List[Detection], path: Optional[List],
                              pose: Optional[Pose]) -> np.ndarray:
        """Create comprehensive annotated frame"""
        
        # Start with SLAM annotated frame
        annotated = slam_frame.copy() if slam_frame is not None else original_frame.copy()
        
        # Add object detection annotations
        annotated = self.detector.annotate_frame(annotated, detections)
        
        # Add path visualization
        if path and pose:
            annotated = self.planner.visualize_path(annotated, path, self.camera_matrix)
        
        # Add system status overlay
        annotated = self._add_status_overlay(annotated)
        
        return annotated
    
    def _add_status_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Add system status overlay to frame"""
        overlay = frame.copy()
        
        # Status panel background
        cv2.rectangle(overlay, (10, frame.shape[0] - 150), 
                     (400, frame.shape[0] - 10), (0, 0, 0), -1)
        cv2.rectangle(overlay, (10, frame.shape[0] - 150), 
                     (400, frame.shape[0] - 10), (255, 255, 255), 2)
        
        # Status text
        y_offset = frame.shape[0] - 130
        line_height = 20
        
        # Navigation mode
        mode_text = f"Mode: {self.navigation_mode.upper()}"
        cv2.putText(overlay, mode_text, (20, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y_offset += line_height
        
        # Target object
        if self.target_object:
            target_text = f"Target: {self.target_object}"
            cv2.putText(overlay, target_text, (20, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y_offset += line_height
        
        # SLAM status
        slam_text = f"SLAM: {self.current_state.tracking_status}"
        color = (0, 255, 0) if self.current_state.tracking_status == 'TRACKING' else (0, 0, 255)
        cv2.putText(overlay, slam_text, (20, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        y_offset += line_height
        
        # Performance info
        if self.processing_times:
            avg_time = np.mean(self.processing_times)
            fps = 1.0 / avg_time if avg_time > 0 else 0
            perf_text = f"FPS: {fps:.1f}"
            cv2.putText(overlay, perf_text, (20, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return overlay
    
    def set_target_object(self, object_name: str):
        """
        Set target object for navigation using Zero-Shot YOLOE
        
        Args:
            object_name: Name of object to find and navigate to
        """
        self.target_object = object_name
        self.navigation_mode = 'searching'
        self.target_search_start_time = time.time()  # Start search timer
        self.target_not_found_announced = False  # Reset announcement flag
        self.planner.clear_goal()
        
        # Update YOLOE zero-shot classes with the new target
        self.detector.update_target(object_name)
        
        self.logger.info(f"Target object set: {object_name}")
        self.voice_guidance.announce_status(f"Searching for {object_name}")
    
    def clear_target(self):
        """Clear current target and stop navigation"""
        self.target_object = None
        self.navigation_mode = 'idle'
        self.planner.clear_goal()
        
        # Optimization: Clear the voice queue immediately so it stops talking
        self.voice_guidance.clear_queue()
        
        self.logger.info("Navigation target cleared")
        self.voice_guidance.announce_status("Navigation stopped")
    
    def get_available_objects(self) -> List[str]:
        """Get list of detectable object types"""
        return list(self.detector.navigation_classes.values())
    
    def get_system_status(self) -> Dict:
        """Get comprehensive system status"""
        avg_processing_time = np.mean(self.processing_times) if self.processing_times else 0
        
        return {
            'navigation_mode': self.navigation_mode,
            'target_object': self.target_object,
            'slam_status': self.current_state.tracking_status,
            'map_points': self.current_state.map_points_count,
            'keyframes': len(self.slam.keyframes),
            'detections_count': len(self.current_state.detections),
            'processing_fps': 1.0 / avg_processing_time if avg_processing_time > 0 else 0,
            'voice_enabled': self.voice_guidance.enabled,
            'frame_count': self.frame_count
        }
    
    def save_session(self, filename: str):
        """Save current SLAM session"""
        self.slam.save_map(filename)
        self.logger.info(f"Session saved to {filename}")
    
    def reset_system(self):
        """Reset entire navigation system"""
        self.slam.reset()
        self.planner.clear_goal()
        self.voice_guidance.clear_queue()
        
        self.navigation_mode = 'idle'
        self.target_object = None
        self.frame_count = 0
        self.processing_times.clear()
        
        self.logger.info("Navigation system reset")
        self.voice_guidance.announce_status("System reset")
    
    def shutdown(self):
        """Shutdown navigation system"""
        self.voice_guidance.shutdown()
        self.logger.info("Navigation system shutdown")