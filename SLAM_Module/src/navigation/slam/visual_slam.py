import cv2
import numpy as np
from typing import Tuple, List, Optional, Dict
import logging
from dataclasses import dataclass
from scipy.spatial.transform import Rotation as R
import open3d as o3d

@dataclass
class Pose:
    """Camera pose representation"""
    position: np.ndarray  # 3D position
    rotation: np.ndarray  # 3x3 rotation matrix
    timestamp: float
    
    def to_transformation_matrix(self) -> np.ndarray:
        """Convert to 4x4 transformation matrix"""
        T = np.eye(4)
        T[:3, :3] = self.rotation
        T[:3, 3] = self.position
        return T

@dataclass
class MapPoint:
    """3D map point representation"""
    position: np.ndarray  # 3D coordinates
    descriptor: np.ndarray  # Feature descriptor
    observations: List[int]  # Frame IDs where this point was observed
    color: np.ndarray = None  # RGB color

class VisualSLAM:
    """Visual SLAM implementation using ORB features and Bundle Adjustment"""
    
    def __init__(self, camera_matrix: np.ndarray, dist_coeffs: np.ndarray):
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        
        # ORB feature detector
        self.orb = cv2.ORB_create(nfeatures=1000)
        
        # Feature matcher
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        
        # SLAM state
        self.poses: List[Pose] = []
        self.map_points: List[MapPoint] = []
        self.keyframes: List[Dict] = []
        
        # Current frame data
        self.current_frame_id = 0
        self.previous_frame = None
        self.previous_keypoints = None
        self.previous_descriptors = None
        
        # Tracking state
        self.is_initialized = False
        self.lost_tracking = False
        
        # Parameters
        self.min_matches = 50
        self.keyframe_threshold = 0.7  # Minimum overlap for keyframe insertion
        
        # Optical Flow parameters
        self.lk_params = dict(winSize=(21, 21), maxLevel=3,
                             criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        self.tracking_points = None
        self.tracking_frame = None
        
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
    def process_frame(self, frame: np.ndarray, timestamp: float) -> Tuple[Optional[Pose], np.ndarray]:
        """
        Process a new frame and update SLAM state
        
        Args:
            frame: Input image
            timestamp: Frame timestamp
            
        Returns:
            Tuple of (estimated pose, annotated frame)
        """
        # Convert to grayscale if needed
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame.copy()
            
        # Detect features
        keypoints, descriptors = self.orb.detectAndCompute(gray, None)
        
        if descriptors is None:
            self.logger.warning("No features detected in frame")
            return None, frame
            
        # Initialize SLAM if this is the first frame
        if not self.is_initialized:
            return self._initialize_slam(frame, gray, keypoints, descriptors, timestamp)
            
        # Track features and estimate pose
        pose = self._track_frame(gray, keypoints, descriptors, timestamp)
        
        # Update previous frame data
        self.previous_frame = gray.copy()
        self.previous_keypoints = keypoints
        self.previous_descriptors = descriptors
        self.current_frame_id += 1
        
        # Draw features and pose on frame
        annotated_frame = self._annotate_frame(frame, keypoints, pose)
        
        return pose, annotated_frame
        
    def _initialize_slam(self, frame: np.ndarray, gray: np.ndarray, 
                        keypoints: List, descriptors: np.ndarray, 
                        timestamp: float) -> Tuple[Optional[Pose], np.ndarray]:
        """Initialize SLAM with the first frame"""
        
        # Store first frame as reference
        self.previous_frame = gray.copy()
        self.previous_keypoints = keypoints
        self.previous_descriptors = descriptors
        
        # Initialize pose at origin
        initial_pose = Pose(
            position=np.zeros(3),
            rotation=np.eye(3),
            timestamp=timestamp
        )
        
        self.poses.append(initial_pose)
        
        # Create initial keyframe
        keyframe = {
            'id': self.current_frame_id,
            'pose': initial_pose,
            'keypoints': keypoints,
            'descriptors': descriptors,
            'frame': gray.copy()
        }
        self.keyframes.append(keyframe)
        
        self.is_initialized = True
        self.current_frame_id += 1
        
        # Initialize tracking points for optical flow
        self.tracking_points = np.float32([kp.pt for kp in keypoints]).reshape(-1, 1, 2)
        self.tracking_frame = gray.copy()

        self.logger.info("SLAM initialized with first frame")
        
        # Annotate frame
        annotated_frame = cv2.drawKeypoints(frame, keypoints, None, color=(0, 255, 0))
        
        return initial_pose, annotated_frame
        
    def _track_frame(self, gray: np.ndarray, keypoints: List, 
                    descriptors: np.ndarray, timestamp: float) -> Optional[Pose]:
        """Track features and estimate camera pose"""
        
        if self.previous_descriptors is None:
            return None
            
        # Try Optical Flow tracking first if we have points from previous frame
        use_optical_flow = False
        if self.tracking_points is not None and self.tracking_frame is not None:
            p1, st, err = cv2.calcOpticalFlowPyrLK(self.tracking_frame, gray, self.tracking_points, None, **self.lk_params)
            
            # Select good points
            if st is not None:
                good_new = p1[st == 1]
                good_old = self.tracking_points[st == 1]
                
                if len(good_new) > self.min_matches:
                    current_pts = good_new
                    previous_pts = good_old
                    use_optical_flow = True
                    self.logger.debug(f"Using Optical Flow tracking: {len(good_new)} points")

        if not use_optical_flow:
            # Fallback to ORB matching
            matches = self.matcher.match(descriptors, self.previous_descriptors)
            matches = sorted(matches, key=lambda x: x.distance)
            
            if len(matches) < self.min_matches:
                self.logger.warning(f"Insufficient matches: {len(matches)}")
                self.lost_tracking = True
                return None
                
            current_pts = np.float32([keypoints[m.queryIdx].pt for m in matches])
            previous_pts = np.float32([self.previous_keypoints[m.trainIdx].pt for m in matches])
            mask = None
        else:
            mask = None

        # Estimate essential matrix
        E, em_mask = cv2.findEssentialMat(
            current_pts, previous_pts, 
            self.camera_matrix, 
            method=cv2.RANSAC,
            prob=0.999,
            threshold=1.0
        )
        
        if E is None:
            self.logger.warning("Failed to estimate essential matrix")
            return None
            
        # Recover pose from essential matrix
        _, R_est, t_est, _ = cv2.recoverPose(
            E, current_pts, previous_pts, self.camera_matrix, mask=em_mask
        )
        
        # Update tracking points for next frame
        if em_mask is not None:
            self.tracking_points = current_pts[em_mask.flatten() == 1].reshape(-1, 1, 2)
        else:
            self.tracking_points = current_pts.reshape(-1, 1, 2)
        self.tracking_frame = gray.copy()

        # Get previous pose
        if len(self.poses) == 0:
            return None
            
        prev_pose = self.poses[-1]
        
        # Compose with previous pose
        R_new = prev_pose.rotation @ R_est.T
        t_new = prev_pose.position - prev_pose.rotation @ t_est.flatten()
        
        new_pose = Pose(
            position=t_new,
            rotation=R_new,
            timestamp=timestamp
        )
        
        self.poses.append(new_pose)
        self.lost_tracking = False
        
        # Check if we need a new keyframe
        # If we used optical flow, we might still need keyframes to maintain map
        if use_optical_flow:
            # Heuristic for keyframe when using optical flow
            if self.current_frame_id % 15 == 0: # Every 15 frames if tracking well
                self._insert_keyframe(gray, keypoints, descriptors, new_pose)
        else:
            # Use overlap-based heuristic for ORB matching
            if self._should_insert_keyframe(matches):
                self._insert_keyframe(gray, keypoints, descriptors, new_pose)
            
        return new_pose
        
    def _should_insert_keyframe(self, matches: List) -> bool:
        """Determine if a new keyframe should be inserted"""
        if len(self.keyframes) == 0:
            return True
            
        # Simple heuristic: insert keyframe if number of matches drops significantly
        last_keyframe = self.keyframes[-1]
        overlap_ratio = len(matches) / len(last_keyframe['keypoints'])
        
        return overlap_ratio < self.keyframe_threshold
        
    def _insert_keyframe(self, gray: np.ndarray, keypoints: List, 
                        descriptors: np.ndarray, pose: Pose):
        """Insert a new keyframe"""
        keyframe = {
            'id': self.current_frame_id,
            'pose': pose,
            'keypoints': keypoints,
            'descriptors': descriptors,
            'frame': gray.copy()
        }
        
        self.keyframes.append(keyframe)
        self.logger.info(f"Inserted keyframe {self.current_frame_id}")
        
        # Triangulate new map points
        self._triangulate_new_points(keyframe)
        
    def _triangulate_new_points(self, current_keyframe: Dict):
        """Triangulate new 3D map points between keyframes"""
        if len(self.keyframes) < 2:
            return
            
        # Get previous keyframe
        prev_keyframe = self.keyframes[-2]
        
        # Match features between keyframes
        matches = self.matcher.match(
            current_keyframe['descriptors'], 
            prev_keyframe['descriptors']
        )
        
        if len(matches) < 10:
            return
            
        # Extract matched points
        pts1 = np.float32([current_keyframe['keypoints'][m.queryIdx].pt for m in matches])
        pts2 = np.float32([prev_keyframe['keypoints'][m.trainIdx].pt for m in matches])
        
        # Get projection matrices
        P1 = self.camera_matrix @ np.hstack([
            current_keyframe['pose'].rotation, 
            current_keyframe['pose'].position.reshape(-1, 1)
        ])
        P2 = self.camera_matrix @ np.hstack([
            prev_keyframe['pose'].rotation, 
            prev_keyframe['pose'].position.reshape(-1, 1)
        ])
        
        # Triangulate points
        points_4d = cv2.triangulatePoints(P2, P1, pts2.T, pts1.T)
        points_3d = points_4d[:3] / points_4d[3]
        
        # Add valid points to map
        for i, point_3d in enumerate(points_3d.T):
            if self._is_valid_3d_point(point_3d):
                map_point = MapPoint(
                    position=point_3d,
                    descriptor=current_keyframe['descriptors'][matches[i].queryIdx],
                    observations=[prev_keyframe['id'], current_keyframe['id']]
                )
                self.map_points.append(map_point)
                
    def _is_valid_3d_point(self, point_3d: np.ndarray) -> bool:
        """Check if a 3D point is valid"""
        # Check if point is in front of camera and within reasonable distance
        return (point_3d[2] > 0 and 
                np.linalg.norm(point_3d) < 100 and 
                np.linalg.norm(point_3d) > 0.1)
        
    def _annotate_frame(self, frame: np.ndarray, keypoints: List, 
                       pose: Optional[Pose]) -> np.ndarray:
        """Annotate frame with features and pose information"""
        annotated = frame.copy()
        
        # Draw keypoints
        annotated = cv2.drawKeypoints(annotated, keypoints, None, color=(0, 255, 0))
        
        # Draw pose information
        if pose is not None:
            # Draw coordinate axes
            axis_length = 0.5
            axis_points = np.array([
                [0, 0, 0],
                [axis_length, 0, 0],  # X-axis (red)
                [0, axis_length, 0],  # Y-axis (green)
                [0, 0, axis_length]   # Z-axis (blue)
            ])
            
            # Transform to camera coordinates
            axis_cam = pose.rotation.T @ (axis_points.T - pose.position.reshape(-1, 1))
            
            # Project to image
            axis_img, _ = cv2.projectPoints(
                axis_cam.T, np.zeros(3), np.zeros(3), 
                self.camera_matrix, self.dist_coeffs
            )
            axis_img = axis_img.reshape(-1, 2).astype(int)
            
            if all(0 <= pt[0] < frame.shape[1] and 0 <= pt[1] < frame.shape[0] 
                   for pt in axis_img):
                # Draw axes
                cv2.arrowedLine(annotated, tuple(axis_img[0]), tuple(axis_img[1]), 
                               (0, 0, 255), 3)  # X-axis (red)
                cv2.arrowedLine(annotated, tuple(axis_img[0]), tuple(axis_img[2]), 
                               (0, 255, 0), 3)  # Y-axis (green)
                cv2.arrowedLine(annotated, tuple(axis_img[0]), tuple(axis_img[3]), 
                               (255, 0, 0), 3)  # Z-axis (blue)
            
            # Draw pose text
            pose_text = f"Pos: [{pose.position[0]:.2f}, {pose.position[1]:.2f}, {pose.position[2]:.2f}]"
            cv2.putText(annotated, pose_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Draw tracking status
            status_text = "TRACKING" if not self.lost_tracking else "LOST"
            color = (0, 255, 0) if not self.lost_tracking else (0, 0, 255)
            cv2.putText(annotated, status_text, (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Draw map info
            map_text = f"Map Points: {len(self.map_points)}, Keyframes: {len(self.keyframes)}"
            cv2.putText(annotated, map_text, (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return annotated
        
    def get_trajectory(self) -> np.ndarray:
        """Get camera trajectory as array of positions"""
        if not self.poses:
            return np.array([])
        return np.array([pose.position for pose in self.poses])
        
    def get_map_points(self) -> np.ndarray:
        """Get 3D map points"""
        if not self.map_points:
            return np.array([])
        return np.array([point.position for point in self.map_points])
        
    def save_map(self, filename: str):
        """Save map to file"""
        map_data = {
            'poses': np.array([(pose.position, pose.rotation, pose.timestamp) for pose in self.poses], dtype=object),
            'map_points': np.array([point.position for point in self.map_points], dtype=object),
            'camera_matrix': self.camera_matrix,
            'dist_coeffs': self.dist_coeffs
        }
        np.savez(filename, **map_data)
        self.logger.info(f"Map saved to {filename}")
        
    def reset(self):
        """Reset SLAM state"""
        self.poses.clear()
        self.map_points.clear()
        self.keyframes.clear()
        self.current_frame_id = 0
        self.is_initialized = False
        self.lost_tracking = False
        self.previous_frame = None
        self.previous_keypoints = None
        self.previous_descriptors = None
        self.logger.info("SLAM state reset")