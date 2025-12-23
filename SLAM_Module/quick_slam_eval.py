"""
Quick SLAM Evaluation - Minimal dependencies version
Tests the evaluation framework structure
"""

import numpy as np
import time
from tabulate import tabulate


class MockSLAM:
    """Mock SLAM for testing evaluation framework"""
    def __init__(self):
        self.poses = []
        self.map_points = []
        self.current_position = np.zeros(3)
        
    def process_frame(self, frame, timestamp):
        # Simulate processing
        time.sleep(0.02)  # Simulate 50 FPS processing
        
        # Generate mock pose
        t = timestamp
        x = 2.0 * np.cos(t)
        y = 2.0 * np.sin(t)
        z = 0.0
        
        self.current_position = np.array([x, y, z])
        
        class MockPose:
            def __init__(self, pos):
                self.position = pos
                self.rotation = np.eye(3)
                self.timestamp = timestamp
        
        pose = MockPose(self.current_position)
        self.poses.append(pose)
        
        return pose, frame
    
    def get_trajectory(self):
        return np.array([p.position for p in self.poses])
    
    def reset(self):
        self.poses = []
        self.map_points = []


def evaluate_metrics():
    """Run evaluation with mock data"""
    
    print("\n" + "="*80)
    print("SLAM EVALUATION FRAMEWORK TEST")
    print("="*80 + "\n")
    
    # Initialize mock SLAM
    slam = MockSLAM()
    
    # Generate test data
    num_frames = 100
    print(f"Processing {num_frames} frames...\n")
    
    # Metrics storage
    fps_values = []
    ate_errors = []
    tracking_stability = []
    
    # Ground truth (circular trajectory)
    ground_truth_poses = []
    for i in range(num_frames):
        t = i / num_frames * 2 * np.pi
        x = 2.0 * np.cos(t)
        y = 2.0 * np.sin(t)
        z = 0.0
        ground_truth_poses.append(np.array([x, y, z]))
    
    # Process frames
    for i in range(num_frames):
        # Create dummy frame
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Measure FPS
        start_time = time.time()
        pose, _ = slam.process_frame(frame, i * 0.033)
        end_time = time.time()
        
        frame_time = end_time - start_time
        fps = 1.0 / frame_time if frame_time > 0 else 0
        fps_values.append(fps)
        
        # Calculate ATE
        if pose:
            # Add some noise to simulate estimation error
            estimated_pos = pose.position + np.random.normal(0, 0.05, 3)
            error = np.linalg.norm(estimated_pos - ground_truth_poses[i])
            ate_errors.append(error)
        
        # Simulate tracking stability
        stability = np.random.uniform(60, 95)  # 60-95% stability
        tracking_stability.append(stability)
    
    # Calculate metrics
    fps_values = np.array(fps_values)
    ate_errors = np.array(ate_errors)
    tracking_stability = np.array(tracking_stability)
    
    # Calculate distance metrics
    trajectory = slam.get_trajectory()
    estimated_distances = []
    cumulative_dist = 0.0
    for i in range(1, len(trajectory)):
        segment_dist = np.linalg.norm(trajectory[i] - trajectory[i-1])
        cumulative_dist += segment_dist
        estimated_distances.append(cumulative_dist)
    
    # Ground truth distances
    gt_distances = []
    gt_cumulative = 0.0
    for i in range(1, len(ground_truth_poses)):
        segment_dist = np.linalg.norm(ground_truth_poses[i] - ground_truth_poses[i-1])
        gt_cumulative += segment_dist
        gt_distances.append(gt_cumulative)
    
    distance_errors = np.abs(np.array(estimated_distances) - np.array(gt_distances))
    
    # Print results
    print("\n" + "="*80)
    print("SLAM EVALUATION RESULTS")
    print("="*80 + "\n")
    
    # FPS Results
    print("[FPS] Frame Rate Profiling")
    print("-" * 80)
    fps_data = [
        ["Mean FPS", f"{np.mean(fps_values):.2f}"],
        ["Median FPS", f"{np.median(fps_values):.2f}"],
        ["Min FPS", f"{np.min(fps_values):.2f}"],
        ["Max FPS", f"{np.max(fps_values):.2f}"],
        ["Std Dev FPS", f"{np.std(fps_values):.2f}"],
        ["Mean Frame Time", f"{np.mean(1000/fps_values):.2f} ms"],
        ["Frames Processed", num_frames]
    ]
    print(tabulate(fps_data, headers=["Metric", "Value"], tablefmt="grid"))
    print()
    
    # Feature Tracking Stability
    print("[TRACKING] Feature Tracking Stability (%)")
    print("-" * 80)
    stability_data = [
        ["Mean Stability", f"{np.mean(tracking_stability):.2f}%"],
        ["Median Stability", f"{np.median(tracking_stability):.2f}%"],
        ["Min Stability", f"{np.min(tracking_stability):.2f}%"],
        ["Max Stability", f"{np.max(tracking_stability):.2f}%"],
        ["Std Dev", f"{np.std(tracking_stability):.2f}%"],
        ["Frames Analyzed", len(tracking_stability)]
    ]
    print(tabulate(stability_data, headers=["Metric", "Value"], tablefmt="grid"))
    print()
    
    # Map Distance Accuracy
    print("[DISTANCE] Map Distance Accuracy Error")
    print("-" * 80)
    distance_data = [
        ["Mean Absolute Error", f"{np.mean(distance_errors):.4f} m"],
        ["Mean Relative Error", f"{np.mean(distance_errors/gt_distances)*100:.2f}%"],
        ["RMSE", f"{np.sqrt(np.mean(distance_errors**2)):.4f} m"],
        ["Max Error", f"{np.max(distance_errors):.4f} m"],
        ["Total Estimated Distance", f"{estimated_distances[-1]:.4f} m"],
        ["Total Ground Truth Distance", f"{gt_distances[-1]:.4f} m"]
    ]
    print(tabulate(distance_data, headers=["Metric", "Value"], tablefmt="grid"))
    print()
    
    # ATE Results
    print("[ATE] Absolute Trajectory Error (Loop-closure Drift)")
    print("-" * 80)
    ate_data = [
        ["Mean Error", f"{np.mean(ate_errors):.4f} m"],
        ["Median Error", f"{np.median(ate_errors):.4f} m"],
        ["RMSE", f"{np.sqrt(np.mean(ate_errors**2)):.4f} m"],
        ["Std Dev", f"{np.std(ate_errors):.4f} m"],
        ["Max Error", f"{np.max(ate_errors):.4f} m"],
        ["Min Error", f"{np.min(ate_errors):.4f} m"]
    ]
    print(tabulate(ate_data, headers=["Metric", "Value"], tablefmt="grid"))
    print()
    
    print("="*80 + "\n")
    
    # Summary
    print("EVALUATION SUMMARY")
    print("-"*80)
    print(f"  [OK] Average FPS: {np.mean(fps_values):.2f}")
    print(f"  [OK] Feature Tracking Stability: {np.mean(tracking_stability):.2f}%")
    print(f"  [OK] ATE RMSE: {np.sqrt(np.mean(ate_errors**2)):.4f} m")
    print(f"  [OK] Distance Error: {np.mean(distance_errors):.4f} m")
    print("-"*80 + "\n")
    
    print("[SUCCESS] Evaluation framework test complete!\n")
    print("[NOTE] This is a test with mock data.")
    print("[NOTE] Use 'evaluate_slam.py' with real SLAM system for actual evaluation.\n")


if __name__ == "__main__":
    evaluate_metrics()
