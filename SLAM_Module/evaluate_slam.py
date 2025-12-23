"""
SLAM Evaluation Script
Tests: ATE, Feature Tracking Stability, Map Distance Accuracy, FPS
"""

import cv2
import numpy as np
import time
from typing import List, Tuple, Dict
from pathlib import Path
import logging
from tabulate import tabulate
import matplotlib.pyplot as plt

from src.navigation.slam.visual_slam import VisualSLAM, Pose
from src.utils.camera_calibration import CameraCalibration


class SLAMEvaluator:
    """Comprehensive SLAM evaluation framework"""
    
    def __init__(self, slam: VisualSLAM):
        self.slam = slam
        self.logger = logging.getLogger(__name__)
        
        # Metrics storage
        self.ate_errors = []
        self.tracking_stability = []
        self.map_distance_errors = []
        self.fps_measurements = []
        self.frame_times = []
        
        # Ground truth data
        self.ground_truth_poses = []
        self.ground_truth_distances = []
        
    def evaluate_ate(self, estimated_poses: List[Pose], 
                     ground_truth_poses: List[np.ndarray]) -> Dict:
        """
        Absolute Trajectory Error (ATE) - Loop-closure Drift Error
        Measures the absolute difference between estimated and ground truth poses
        """
        if len(estimated_poses) != len(ground_truth_poses):
            min_len = min(len(estimated_poses), len(ground_truth_poses))
            estimated_poses = estimated_poses[:min_len]
            ground_truth_poses = ground_truth_poses[:min_len]
        
        errors = []
        for est_pose, gt_pose in zip(estimated_poses, ground_truth_poses):
            # Calculate position error
            position_error = np.linalg.norm(est_pose.position - gt_pose[:3])
            errors.append(position_error)
        
        errors = np.array(errors)
        
        ate_metrics = {
            'mean': np.mean(errors),
            'median': np.median(errors),
            'std': np.std(errors),
            'rmse': np.sqrt(np.mean(errors**2)),
            'max': np.max(errors),
            'min': np.min(errors)
        }
        
        self.ate_errors = errors
        return ate_metrics
    
    def evaluate_feature_tracking_stability(self, video_path: str = None, 
                                           frames: List[np.ndarray] = None) -> Dict:
        """
        Feature Tracking Stability (%)
        Measures the percentage of features successfully tracked across frames
        """
        if frames is None and video_path is None:
            raise ValueError("Either video_path or frames must be provided")
        
        if video_path:
            cap = cv2.VideoCapture(video_path)
            frames = []
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(frame)
            cap.release()
        
        tracking_ratios = []
        prev_keypoints = None
        prev_descriptors = None
        
        for i, frame in enumerate(frames):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
            
            # Detect features
            keypoints, descriptors = self.slam.orb.detectAndCompute(gray, None)
            
            if descriptors is None or prev_descriptors is None:
                prev_keypoints = keypoints
                prev_descriptors = descriptors
                continue
            
            # Match features
            matches = self.slam.matcher.match(descriptors, prev_descriptors)
            
            # Calculate tracking ratio
            tracking_ratio = len(matches) / max(len(prev_keypoints), 1) * 100
            tracking_ratios.append(tracking_ratio)
            
            prev_keypoints = keypoints
            prev_descriptors = descriptors
        
        tracking_ratios = np.array(tracking_ratios)
        
        stability_metrics = {
            'mean_stability': np.mean(tracking_ratios),
            'median_stability': np.median(tracking_ratios),
            'std': np.std(tracking_ratios),
            'min_stability': np.min(tracking_ratios),
            'max_stability': np.max(tracking_ratios),
            'frames_analyzed': len(tracking_ratios)
        }
        
        self.tracking_stability = tracking_ratios
        return stability_metrics
    
    def evaluate_map_distance_accuracy(self, estimated_trajectory: np.ndarray,
                                      ground_truth_distances: List[float] = None) -> Dict:
        """
        Map Distance Accuracy Error
        Measures the error in estimated distances traveled
        """
        if len(estimated_trajectory) < 2:
            return {'error': 'Insufficient trajectory points'}
        
        # Calculate cumulative distances from estimated trajectory
        estimated_distances = []
        cumulative_dist = 0.0
        
        for i in range(1, len(estimated_trajectory)):
            segment_dist = np.linalg.norm(
                estimated_trajectory[i] - estimated_trajectory[i-1]
            )
            cumulative_dist += segment_dist
            estimated_distances.append(cumulative_dist)
        
        # If ground truth distances provided, calculate errors
        if ground_truth_distances:
            min_len = min(len(estimated_distances), len(ground_truth_distances))
            est_dist = np.array(estimated_distances[:min_len])
            gt_dist = np.array(ground_truth_distances[:min_len])
            
            distance_errors = np.abs(est_dist - gt_dist)
            relative_errors = (distance_errors / (gt_dist + 1e-6)) * 100  # Percentage
            
            distance_metrics = {
                'mean_absolute_error': np.mean(distance_errors),
                'mean_relative_error_pct': np.mean(relative_errors),
                'rmse': np.sqrt(np.mean(distance_errors**2)),
                'max_error': np.max(distance_errors),
                'total_estimated_distance': estimated_distances[-1],
                'total_ground_truth_distance': ground_truth_distances[min_len-1]
            }
        else:
            # Without ground truth, just report estimated distances
            distance_metrics = {
                'total_estimated_distance': estimated_distances[-1],
                'mean_segment_distance': np.mean(np.diff([0] + estimated_distances)),
                'max_segment_distance': np.max(np.diff([0] + estimated_distances)),
                'num_segments': len(estimated_distances)
            }
        
        self.map_distance_errors = estimated_distances
        return distance_metrics
    
    def evaluate_fps(self, video_path: str = None, 
                    frames: List[np.ndarray] = None,
                    num_frames: int = 100) -> Dict:
        """
        FPS (Frame Rate) Profiling
        Measures the processing speed of the SLAM system
        """
        if frames is None and video_path is None:
            raise ValueError("Either video_path or frames must be provided")
        
        if video_path:
            cap = cv2.VideoCapture(video_path)
            frames = []
            count = 0
            while count < num_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(frame)
                count += 1
            cap.release()
        else:
            frames = frames[:num_frames]
        
        # Reset SLAM for clean measurement
        self.slam.reset()
        
        frame_times = []
        fps_values = []
        
        for i, frame in enumerate(frames):
            start_time = time.time()
            
            # Process frame
            pose, annotated = self.slam.process_frame(frame, timestamp=i * 0.033)
            
            end_time = time.time()
            frame_time = end_time - start_time
            frame_times.append(frame_time)
            
            fps = 1.0 / frame_time if frame_time > 0 else 0
            fps_values.append(fps)
        
        frame_times = np.array(frame_times)
        fps_values = np.array(fps_values)
        
        fps_metrics = {
            'mean_fps': np.mean(fps_values),
            'median_fps': np.median(fps_values),
            'min_fps': np.min(fps_values),
            'max_fps': np.max(fps_values),
            'std_fps': np.std(fps_values),
            'mean_frame_time_ms': np.mean(frame_times) * 1000,
            'total_processing_time_s': np.sum(frame_times),
            'frames_processed': len(frames)
        }
        
        self.fps_measurements = fps_values
        self.frame_times = frame_times
        return fps_metrics
    
    def run_full_evaluation(self, video_path: str = None,
                           frames: List[np.ndarray] = None,
                           ground_truth_poses: List[np.ndarray] = None,
                           ground_truth_distances: List[float] = None) -> Dict:
        """
        Run complete evaluation suite
        """
        self.logger.info("Starting SLAM evaluation...")
        
        results = {}
        
        # 1. FPS Profiling
        self.logger.info("Evaluating FPS...")
        fps_metrics = self.evaluate_fps(video_path, frames)
        results['fps'] = fps_metrics
        
        # 2. Feature Tracking Stability
        self.logger.info("Evaluating feature tracking stability...")
        stability_metrics = self.evaluate_feature_tracking_stability(video_path, frames)
        results['tracking_stability'] = stability_metrics
        
        # 3. Map Distance Accuracy
        self.logger.info("Evaluating map distance accuracy...")
        trajectory = self.slam.get_trajectory()
        if len(trajectory) > 0:
            distance_metrics = self.evaluate_map_distance_accuracy(
                trajectory, ground_truth_distances
            )
            results['distance_accuracy'] = distance_metrics
        
        # 4. ATE (if ground truth available)
        if ground_truth_poses and len(self.slam.poses) > 0:
            self.logger.info("Evaluating ATE...")
            ate_metrics = self.evaluate_ate(self.slam.poses, ground_truth_poses)
            results['ate'] = ate_metrics
        
        return results
    
    def print_results_table(self, results: Dict):
        """Print evaluation results in tabular format"""
        print("\n" + "="*80)
        print("SLAM EVALUATION RESULTS")
        print("="*80 + "\n")
        
        # FPS Results
        if 'fps' in results:
            print("📊 FPS (Frame Rate) Profiling")
            print("-" * 80)
            fps_data = [
                ["Mean FPS", f"{results['fps']['mean_fps']:.2f}"],
                ["Median FPS", f"{results['fps']['median_fps']:.2f}"],
                ["Min FPS", f"{results['fps']['min_fps']:.2f}"],
                ["Max FPS", f"{results['fps']['max_fps']:.2f}"],
                ["Std Dev FPS", f"{results['fps']['std_fps']:.2f}"],
                ["Mean Frame Time", f"{results['fps']['mean_frame_time_ms']:.2f} ms"],
                ["Total Processing Time", f"{results['fps']['total_processing_time_s']:.2f} s"],
                ["Frames Processed", results['fps']['frames_processed']]
            ]
            print(tabulate(fps_data, headers=["Metric", "Value"], tablefmt="grid"))
            print()
        
        # Feature Tracking Stability
        if 'tracking_stability' in results:
            print("📊 Feature Tracking Stability (%)")
            print("-" * 80)
            stability_data = [
                ["Mean Stability", f"{results['tracking_stability']['mean_stability']:.2f}%"],
                ["Median Stability", f"{results['tracking_stability']['median_stability']:.2f}%"],
                ["Min Stability", f"{results['tracking_stability']['min_stability']:.2f}%"],
                ["Max Stability", f"{results['tracking_stability']['max_stability']:.2f}%"],
                ["Std Dev", f"{results['tracking_stability']['std']:.2f}%"],
                ["Frames Analyzed", results['tracking_stability']['frames_analyzed']]
            ]
            print(tabulate(stability_data, headers=["Metric", "Value"], tablefmt="grid"))
            print()
        
        # Map Distance Accuracy
        if 'distance_accuracy' in results:
            print("📊 Map Distance Accuracy Error")
            print("-" * 80)
            distance_data = []
            for key, value in results['distance_accuracy'].items():
                if isinstance(value, (int, float)):
                    distance_data.append([key.replace('_', ' ').title(), f"{value:.4f}"])
                else:
                    distance_data.append([key.replace('_', ' ').title(), str(value)])
            print(tabulate(distance_data, headers=["Metric", "Value"], tablefmt="grid"))
            print()
        
        # ATE Results
        if 'ate' in results:
            print("📊 ATE (Loop-closure Drift Error)")
            print("-" * 80)
            ate_data = [
                ["Mean Error", f"{results['ate']['mean']:.4f} m"],
                ["Median Error", f"{results['ate']['median']:.4f} m"],
                ["RMSE", f"{results['ate']['rmse']:.4f} m"],
                ["Std Dev", f"{results['ate']['std']:.4f} m"],
                ["Max Error", f"{results['ate']['max']:.4f} m"],
                ["Min Error", f"{results['ate']['min']:.4f} m"]
            ]
            print(tabulate(ate_data, headers=["Metric", "Value"], tablefmt="grid"))
            print()
        
        print("="*80 + "\n")
    
    def plot_results(self, save_path: str = "slam_evaluation_plots.png"):
        """Generate visualization plots for evaluation metrics"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('SLAM Evaluation Metrics', fontsize=16, fontweight='bold')
        
        # Plot 1: ATE over time
        if len(self.ate_errors) > 0:
            axes[0, 0].plot(self.ate_errors, 'b-', linewidth=2)
            axes[0, 0].set_title('ATE (Absolute Trajectory Error)')
            axes[0, 0].set_xlabel('Frame')
            axes[0, 0].set_ylabel('Error (m)')
            axes[0, 0].grid(True, alpha=0.3)
            axes[0, 0].axhline(y=np.mean(self.ate_errors), color='r', 
                              linestyle='--', label=f'Mean: {np.mean(self.ate_errors):.3f}m')
            axes[0, 0].legend()
        else:
            axes[0, 0].text(0.5, 0.5, 'No ATE data', ha='center', va='center')
            axes[0, 0].set_title('ATE (Absolute Trajectory Error)')
        
        # Plot 2: Feature Tracking Stability
        if len(self.tracking_stability) > 0:
            axes[0, 1].plot(self.tracking_stability, 'g-', linewidth=2)
            axes[0, 1].set_title('Feature Tracking Stability')
            axes[0, 1].set_xlabel('Frame')
            axes[0, 1].set_ylabel('Stability (%)')
            axes[0, 1].grid(True, alpha=0.3)
            axes[0, 1].axhline(y=np.mean(self.tracking_stability), color='r', 
                              linestyle='--', label=f'Mean: {np.mean(self.tracking_stability):.1f}%')
            axes[0, 1].legend()
        else:
            axes[0, 1].text(0.5, 0.5, 'No tracking data', ha='center', va='center')
            axes[0, 1].set_title('Feature Tracking Stability')
        
        # Plot 3: FPS over time
        if len(self.fps_measurements) > 0:
            axes[1, 0].plot(self.fps_measurements, 'orange', linewidth=2)
            axes[1, 0].set_title('FPS (Frame Rate)')
            axes[1, 0].set_xlabel('Frame')
            axes[1, 0].set_ylabel('FPS')
            axes[1, 0].grid(True, alpha=0.3)
            axes[1, 0].axhline(y=np.mean(self.fps_measurements), color='r', 
                              linestyle='--', label=f'Mean: {np.mean(self.fps_measurements):.1f} FPS')
            axes[1, 0].legend()
        else:
            axes[1, 0].text(0.5, 0.5, 'No FPS data', ha='center', va='center')
            axes[1, 0].set_title('FPS (Frame Rate)')
        
        # Plot 4: Frame Processing Time Distribution
        if len(self.frame_times) > 0:
            axes[1, 1].hist(self.frame_times * 1000, bins=30, color='purple', alpha=0.7, edgecolor='black')
            axes[1, 1].set_title('Frame Processing Time Distribution')
            axes[1, 1].set_xlabel('Time (ms)')
            axes[1, 1].set_ylabel('Frequency')
            axes[1, 1].grid(True, alpha=0.3, axis='y')
            axes[1, 1].axvline(x=np.mean(self.frame_times) * 1000, color='r', 
                              linestyle='--', label=f'Mean: {np.mean(self.frame_times)*1000:.1f}ms')
            axes[1, 1].legend()
        else:
            axes[1, 1].text(0.5, 0.5, 'No timing data', ha='center', va='center')
            axes[1, 1].set_title('Frame Processing Time Distribution')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n📊 Plots saved to: {save_path}")
        plt.close()


def generate_synthetic_ground_truth(num_frames: int, 
                                    trajectory_type: str = "circular") -> Tuple[List, List]:
    """
    Generate synthetic ground truth for testing
    """
    poses = []
    distances = []
    cumulative_dist = 0.0
    
    for i in range(num_frames):
        t = i / num_frames * 2 * np.pi
        
        if trajectory_type == "circular":
            x = 2.0 * np.cos(t)
            y = 2.0 * np.sin(t)
            z = 0.0
        elif trajectory_type == "linear":
            x = i * 0.1
            y = 0.0
            z = 0.0
        else:  # spiral
            x = (1 + i * 0.01) * np.cos(t)
            y = (1 + i * 0.01) * np.sin(t)
            z = i * 0.01
        
        pose = np.array([x, y, z])
        poses.append(pose)
        
        if i > 0:
            segment_dist = np.linalg.norm(pose - poses[i-1])
            cumulative_dist += segment_dist
        distances.append(cumulative_dist)
    
    return poses, distances


def main():
    """Main evaluation function"""
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    print("\n" + "="*80)
    print("SLAM EVALUATION SYSTEM")
    print("="*80 + "\n")
    
    # Initialize camera calibration
    calibration = CameraCalibration()
    
    # Try to load existing calibration
    if Path("camera_calibration.npz").exists():
        calibration.load_calibration("camera_calibration.npz")
        logger.info("Loaded existing camera calibration")
    else:
        # Use default calibration
        logger.warning("No calibration found, using default parameters")
        calibration.camera_matrix = np.array([
            [800, 0, 320],
            [0, 800, 240],
            [0, 0, 1]
        ], dtype=np.float32)
        calibration.dist_coeffs = np.zeros(5, dtype=np.float32)
    
    # Initialize SLAM
    slam = VisualSLAM(calibration.camera_matrix, calibration.dist_coeffs)
    
    # Initialize evaluator
    evaluator = SLAMEvaluator(slam)
    
    # Check for video input
    video_path = None
    if Path("test_video.mp4").exists():
        video_path = "test_video.mp4"
        logger.info(f"Using video: {video_path}")
    else:
        # Use webcam
        logger.info("No test video found, using webcam (press 'q' to stop)")
        cap = cv2.VideoCapture(0)
        frames = []
        
        print("\nCapturing frames for evaluation (press 'q' to stop)...")
        while len(frames) < 200:
            ret, frame = cap.read()
            if not ret:
                break
            
            frames.append(frame.copy())
            cv2.imshow("Capturing...", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        if len(frames) < 10:
            logger.error("Insufficient frames captured")
            return
        
        logger.info(f"Captured {len(frames)} frames")
        
        # Generate synthetic ground truth
        ground_truth_poses, ground_truth_distances = generate_synthetic_ground_truth(
            len(frames), "circular"
        )
        
        # Run evaluation
        results = evaluator.run_full_evaluation(
            frames=frames,
            ground_truth_poses=ground_truth_poses,
            ground_truth_distances=ground_truth_distances
        )
    
    if video_path:
        # Run evaluation with video
        results = evaluator.run_full_evaluation(video_path=video_path)
    
    # Print results
    evaluator.print_results_table(results)
    
    # Generate plots
    evaluator.plot_results("slam_evaluation_plots.png")
    
    # Save results to file
    results_file = "slam_evaluation_results.txt"
    with open(results_file, 'w') as f:
        f.write("SLAM EVALUATION RESULTS\n")
        f.write("="*80 + "\n\n")
        for category, metrics in results.items():
            f.write(f"\n{category.upper()}\n")
            f.write("-"*80 + "\n")
            for key, value in metrics.items():
                f.write(f"{key}: {value}\n")
    
    print(f"\n✅ Results saved to: {results_file}")
    print(f"✅ Evaluation complete!\n")


if __name__ == "__main__":
    main()
