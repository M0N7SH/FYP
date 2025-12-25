import numpy as np
from typing import List, Tuple, Optional, Dict
import cv2
from dataclasses import dataclass
import logging
from scipy.spatial.distance import euclidean
from filterpy.kalman import KalmanFilter

@dataclass
class NavigationGoal:
    """Navigation goal representation"""
    target_object: str
    target_position: np.ndarray  # 3D position
    priority: float
    timestamp: float

@dataclass
class Obstacle:
    """Obstacle representation"""
    position: np.ndarray  # 3D position
    size: float  # Approximate radius
    type: str  # Object type

@dataclass
class PathPoint:
    """Point in navigation path"""
    position: np.ndarray  # 3D position
    direction: np.ndarray  # Direction vector
    distance_to_goal: float

class PathPlanner:
    """Path planning for smart spectacles navigation"""
    
    def __init__(self, safety_distance: float = 1.0):
        """
        Initialize path planner
        
        Args:
            safety_distance: Minimum distance to maintain from obstacles
        """
        self.safety_distance = safety_distance
        self.current_position = np.zeros(3)
        self.current_goal: Optional[NavigationGoal] = None
        self.obstacles: List[Obstacle] = []
        
        # Kalman filter for position smoothing
        self.position_filter = self._init_kalman_filter()
        
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
    def _init_kalman_filter(self) -> KalmanFilter:
        """Initialize Kalman filter for position tracking"""
        kf = KalmanFilter(dim_x=6, dim_z=3)  # 3D position + velocity
        
        # State transition matrix (constant velocity model)
        dt = 1.0  # Time step
        kf.F = np.array([
            [1, 0, 0, dt, 0, 0],
            [0, 1, 0, 0, dt, 0],
            [0, 0, 1, 0, 0, dt],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1]
        ])
        
        # Measurement matrix (observe position only)
        kf.H = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0]
        ])
        
        # Process noise
        kf.Q *= 0.1
        
        # Measurement noise
        kf.R *= 0.5
        
        # Initial covariance
        kf.P *= 100
        
        return kf
    
    def update_position(self, position: np.ndarray):
        """
        Update current position using Kalman filtering
        
        Args:
            position: Raw position measurement
        """
        # Predict and update Kalman filter
        self.position_filter.predict()
        self.position_filter.update(position)
        
        # Extract filtered position
        self.current_position = self.position_filter.x[:3].copy()
        
    def set_goal(self, target_object: str, target_position: np.ndarray, priority: float = 1.0):
        """
        Set navigation goal
        
        Args:
            target_object: Name of target object
            target_position: 3D position of target
            priority: Goal priority (higher = more important)
        """
        self.current_goal = NavigationGoal(
            target_object=target_object,
            target_position=target_position,
            priority=priority,
            timestamp=cv2.getTickCount() / cv2.getTickFrequency()
        )
        
        self.logger.info(f"Navigation goal set: {target_object} at {target_position}")
    
    def update_obstacles(self, detections: List) -> List[Obstacle]:
        """
        Update obstacle list from object detections
        
        Args:
            detections: List of object detections
            
        Returns:
            Updated obstacle list
        """
        self.obstacles.clear()
        
        # Define obstacle types and their properties
        obstacle_types = {
            'person': 0.5,      # Radius in meters
            'car': 2.0,
            'bicycle': 0.8,
            'chair': 0.4,
            'table': 0.8,
            'wall': 1.0
        }
        
        for detection in detections:
            if detection.class_name in obstacle_types and detection.distance is not None:
                # Estimate 3D position (simplified - assumes object is straight ahead)
                # In a real implementation, you'd use SLAM map points or depth estimation
                obstacle_position = np.array([
                    0.0,  # Assume centered for simplicity
                    0.0,  # Ground level
                    float(detection.distance)  # Distance straight ahead
                ])
                
                obstacle = Obstacle(
                    position=obstacle_position,
                    size=obstacle_types[detection.class_name],
                    type=detection.class_name
                )
                
                self.obstacles.append(obstacle)
        
        return self.obstacles
    
    def plan_path(self) -> Optional[List[PathPoint]]:
        """
        Plan path to current goal avoiding obstacles
        
        Returns:
            List of path points or None if no valid path
        """
        if self.current_goal is None:
            return None
        
        # Simple path planning using potential fields
        path = self._potential_field_planning()
        
        if path:
            self.logger.info(f"Path planned with {len(path)} waypoints")
        else:
            self.logger.warning("No valid path found")
            
        return path
    
    def _potential_field_planning(self) -> Optional[List[PathPoint]]:
        """
        Plan path using artificial potential fields
        
        Returns:
            List of path points
        """
        if self.current_goal is None:
            return None
            
        path_points = []
        current_pos = self.current_position.flatten()
        goal_pos = self.current_goal.target_position.flatten()
        
        max_iterations = 100
        step_size = 0.1
        
        for i in range(max_iterations):
            # Calculate attractive force toward goal
            goal_vector = goal_pos - current_pos
            goal_distance = np.linalg.norm(goal_vector)
            
            if goal_distance < 0.5:  # Reached goal
                break
                
            attractive_force = goal_vector / goal_distance
            
            # Calculate repulsive forces from obstacles
            repulsive_force = np.zeros(3)
            
            for obstacle in self.obstacles:
                obs_vector = (current_pos - obstacle.position).flatten()
                obs_distance = np.linalg.norm(obs_vector)
                
                # Only consider nearby obstacles
                influence_distance = obstacle.size + self.safety_distance + 1.0
                
                if obs_distance < influence_distance and obs_distance > 0:
                    # Repulsive force inversely proportional to distance
                    force_magnitude = (influence_distance - obs_distance) / influence_distance
                    force_direction = obs_vector / obs_distance
                    repulsive_force += force_magnitude * force_direction
            
            # Combine forces
            total_force = attractive_force + repulsive_force
            
            # Normalize and apply step
            if np.linalg.norm(total_force) > 0:
                total_force = total_force / np.linalg.norm(total_force)
                next_pos = current_pos + step_size * total_force
                
                # Check if path is safe
                if self._is_path_safe(current_pos, next_pos):
                    path_point = PathPoint(
                        position=next_pos.copy(),
                        direction=total_force.copy(),
                        distance_to_goal=np.linalg.norm(goal_pos - next_pos)
                    )
                    path_points.append(path_point)
                    current_pos = next_pos
                else:
                    # Try alternative direction
                    alternative_force = self._find_alternative_direction(current_pos, attractive_force)
                    if alternative_force is not None:
                        next_pos = current_pos + step_size * alternative_force
                        if self._is_path_safe(current_pos, next_pos):
                            path_point = PathPoint(
                                position=next_pos.copy(),
                                direction=alternative_force.copy(),
                                distance_to_goal=np.linalg.norm(goal_pos - next_pos)
                            )
                            path_points.append(path_point)
                            current_pos = next_pos
            else:
                break
        
        return path_points if path_points else None
    
    def _is_path_safe(self, start_pos: np.ndarray, end_pos: np.ndarray) -> bool:
        """
        Check if path segment is safe (no collision with obstacles)
        
        Args:
            start_pos: Start position
            end_pos: End position
            
        Returns:
            True if path is safe
        """
        for obstacle in self.obstacles:
            # Check distance from line segment to obstacle center
            distance = self._point_to_line_distance(obstacle.position, start_pos, end_pos)
            
            if distance < obstacle.size + self.safety_distance:
                return False
                
        return True
    
    def _point_to_line_distance(self, point: np.ndarray, line_start: np.ndarray, 
                               line_end: np.ndarray) -> float:
        """
        Calculate distance from point to line segment
        
        Args:
            point: Point coordinates
            line_start: Line segment start
            line_end: Line segment end
            
        Returns:
            Distance to line segment
        """
        # Ensure all inputs are 1D numpy arrays
        point = np.asarray(point, dtype=np.float64).flatten()
        line_start = np.asarray(line_start, dtype=np.float64).flatten()
        line_end = np.asarray(line_end, dtype=np.float64).flatten()
        
        line_vec = line_end - line_start
        point_vec = point - line_start
        
        line_len_sq = float(np.dot(line_vec, line_vec))
        if line_len_sq == 0.0:
            return float(np.linalg.norm(point_vec))
        
        # Project point onto line
        dot_product = np.dot(point_vec, line_vec)
        t = np.clip(dot_product / line_len_sq, 0.0, 1.0)
        projection = line_start + t * line_vec
        
        return float(np.linalg.norm(point - projection))
    
    def _find_alternative_direction(self, current_pos: np.ndarray, 
                                  preferred_direction: np.ndarray) -> Optional[np.ndarray]:
        """
        Find alternative direction when preferred path is blocked
        
        Args:
            current_pos: Current position
            preferred_direction: Preferred movement direction
            
        Returns:
            Alternative direction or None
        """
        # Try rotating the preferred direction
        angles = [np.pi/4, -np.pi/4, np.pi/2, -np.pi/2]  # 45°, -45°, 90°, -90°
        
        for angle in angles:
            # Rotate around Y-axis (vertical)
            rotation_matrix = np.array([
                [np.cos(angle), 0, np.sin(angle)],
                [0, 1, 0],
                [-np.sin(angle), 0, np.cos(angle)]
            ])
            
            alternative_dir = rotation_matrix @ preferred_direction
            test_pos = current_pos + 0.1 * alternative_dir
            
            if self._is_path_safe(current_pos, test_pos):
                return alternative_dir
        
        return None
    
    def get_navigation_instruction(self, path: List[PathPoint]) -> Dict[str, any]:
        """
        Generate navigation instruction based on planned path
        
        Args:
            path: Planned path
            
        Returns:
            Navigation instruction dictionary
        """
        if not path or self.current_goal is None:
            return {
                'instruction': 'No path available',
                'direction': 'stop',
                'distance': 0,
                'confidence': 0
            }
        
        next_point = path[0]
        direction_vector = next_point.direction
        
        # Calculate direction relative to current orientation
        # Assuming forward is positive Z, right is positive X
        forward_component = direction_vector[2]
        right_component = direction_vector[0]
        
        # Determine primary direction
        if abs(forward_component) > abs(right_component):
            if forward_component > 0:
                primary_direction = 'forward'
            else:
                primary_direction = 'backward'
        else:
            if right_component > 0:
                primary_direction = 'right'
            else:
                primary_direction = 'left'
        
        # Generate instruction text
        distance_to_goal = next_point.distance_to_goal
        
        if distance_to_goal < 1.0:
            instruction = f"Almost there! {primary_direction.capitalize()} to reach {self.current_goal.target_object}"
        elif distance_to_goal < 3.0:
            instruction = f"Go {primary_direction} towards {self.current_goal.target_object}"
        else:
            instruction = f"Head {primary_direction} to find {self.current_goal.target_object}"
        
        # Check for obstacles in path
        nearby_obstacles = [obs for obs in self.obstacles 
                          if np.linalg.norm(obs.position - self.current_position) < 2.0]
        
        if nearby_obstacles:
            obstacle_names = [obs.type for obs in nearby_obstacles]
            instruction += f". Watch out for {', '.join(set(obstacle_names))}"
        
        return {
            'instruction': instruction,
            'direction': primary_direction,
            'distance': distance_to_goal,
            'confidence': min(1.0, 1.0 / (distance_to_goal + 0.1)),
            'obstacles': len(nearby_obstacles)
        }
    
    def visualize_path(self, frame: np.ndarray, path: List[PathPoint], 
                      camera_matrix: np.ndarray) -> np.ndarray:
        """
        Visualize planned path on frame
        
        Args:
            frame: Input image
            path: Planned path
            camera_matrix: Camera intrinsic matrix
            
        Returns:
            Annotated frame
        """
        if not path:
            return frame
            
        annotated = frame.copy()
        
        # Project path points to image
        path_points_3d = np.array([point.position for point in path])
        
        # Simple projection (assuming points are in camera coordinate system)
        if len(path_points_3d) > 0:
            # Project to image plane
            path_points_2d = []
            for point_3d in path_points_3d:
                if point_3d[2] > 0:  # In front of camera
                    x = int(camera_matrix[0, 0] * point_3d[0] / point_3d[2] + camera_matrix[0, 2])
                    y = int(camera_matrix[1, 1] * point_3d[1] / point_3d[2] + camera_matrix[1, 2])
                    
                    if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
                        path_points_2d.append((x, y))
            
            # Draw path
            if len(path_points_2d) > 1:
                for i in range(len(path_points_2d) - 1):
                    cv2.line(annotated, path_points_2d[i], path_points_2d[i + 1], 
                            (0, 255, 255), 3)  # Yellow path
                
                # Draw waypoints
                for point in path_points_2d:
                    cv2.circle(annotated, point, 5, (0, 255, 0), -1)  # Green waypoints
        
        return annotated
    
    def clear_goal(self):
        """Clear current navigation goal"""
        self.current_goal = None
        self.logger.info("Navigation goal cleared")