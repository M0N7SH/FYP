# SLAM Evaluation System

Comprehensive evaluation framework for testing Visual SLAM performance with multiple metrics.

## 📊 Evaluation Metrics

### 1. **ATE (Absolute Trajectory Error) - Loop-closure Drift Error**
- Measures the absolute difference between estimated and ground truth poses
- Indicates cumulative drift over time
- Lower values = better accuracy
- **Metrics reported:**
  - Mean, Median, RMSE, Std Dev, Min, Max errors

### 2. **Feature Tracking Stability (%)**
- Measures the percentage of features successfully tracked across consecutive frames
- Indicates robustness of feature detection and matching
- Higher values = more stable tracking
- **Metrics reported:**
  - Mean, Median, Min, Max stability percentages
  - Standard deviation

### 3. **Map Distance Accuracy Error**
- Measures error in estimated distances traveled
- Compares cumulative distance from trajectory vs ground truth
- **Metrics reported:**
  - Mean absolute error
  - Mean relative error (%)
  - RMSE
  - Total estimated vs ground truth distance

### 4. **FPS (Frame Rate) Profiling**
- Measures real-time processing performance
- Critical for real-world deployment
- **Metrics reported:**
  - Mean, Median, Min, Max FPS
  - Frame processing time (ms)
  - Total processing time

## 🚀 Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Run Evaluation with Synthetic Data

```bash
python test_slam_evaluation.py
```

This will:
- Generate synthetic test frames
- Run all evaluation metrics
- Display results in tabular format
- Save plots and detailed results

### Run Evaluation with Real Video

```bash
python evaluate_slam.py
```

Options:
- Place a video file named `test_video.mp4` in the project root
- Or use webcam (press 'q' to stop capture)

## 📈 Output

### Console Output
Tabular results for all metrics displayed in terminal:

```
================================================================================
SLAM EVALUATION RESULTS
================================================================================

📊 FPS (Frame Rate) Profiling
--------------------------------------------------------------------------------
+-------------------------+------------------+
| Metric                  | Value            |
+=========================+==================+
| Mean FPS                | 45.23            |
| Median FPS              | 46.10            |
| Min FPS                 | 32.15            |
| Max FPS                 | 58.92            |
| ...                     | ...              |
+-------------------------+------------------+
```

### Files Generated

1. **slam_evaluation_results.txt** - Detailed text report
2. **slam_evaluation_plots.png** - Visualization plots:
   - ATE over time
   - Feature tracking stability
   - FPS measurements
   - Frame processing time distribution

## 🔧 Usage Examples

### Basic Evaluation

```python
from evaluate_slam import SLAMEvaluator
from src.navigation.slam.visual_slam import VisualSLAM

# Initialize SLAM
slam = VisualSLAM(camera_matrix, dist_coeffs)

# Create evaluator
evaluator = SLAMEvaluator(slam)

# Run evaluation
results = evaluator.run_full_evaluation(
    video_path="test_video.mp4"
)

# Print results
evaluator.print_results_table(results)
```

### Evaluation with Ground Truth

```python
# With ground truth poses and distances
results = evaluator.run_full_evaluation(
    frames=video_frames,
    ground_truth_poses=gt_poses,
    ground_truth_distances=gt_distances
)
```

### Individual Metric Evaluation

```python
# Evaluate only FPS
fps_metrics = evaluator.evaluate_fps(video_path="test.mp4")

# Evaluate only tracking stability
stability_metrics = evaluator.evaluate_feature_tracking_stability(
    frames=frames
)

# Evaluate only ATE
ate_metrics = evaluator.evaluate_ate(
    estimated_poses=slam.poses,
    ground_truth_poses=gt_poses
)
```

## 📊 Understanding Results

### Good Performance Indicators

- **ATE RMSE**: < 0.1m for indoor, < 1.0m for outdoor
- **Feature Tracking Stability**: > 70%
- **FPS**: > 30 for real-time applications
- **Distance Error**: < 5% relative error

### Poor Performance Indicators

- **ATE RMSE**: > 1.0m (significant drift)
- **Feature Tracking Stability**: < 50% (unstable tracking)
- **FPS**: < 15 (too slow for real-time)
- **Distance Error**: > 20% (poor scale estimation)

## 🎯 Customization

### Add Custom Metrics

```python
class CustomSLAMEvaluator(SLAMEvaluator):
    def evaluate_custom_metric(self, data):
        # Your custom evaluation logic
        return metrics
```

### Modify Ground Truth Generation

```python
# Generate different trajectory types
poses, distances = generate_synthetic_ground_truth(
    num_frames=100,
    trajectory_type="linear"  # or "circular", "spiral"
)
```

## 📝 Notes

- Ground truth data is optional but recommended for ATE and distance accuracy
- Synthetic data generation is provided for testing without real ground truth
- All metrics are computed frame-by-frame for detailed analysis
- Results are saved automatically for later review

## 🐛 Troubleshooting

**Issue**: Low FPS
- Solution: Reduce number of ORB features, optimize feature matching

**Issue**: Poor tracking stability
- Solution: Improve lighting, increase feature count, tune matching threshold

**Issue**: High ATE error
- Solution: Implement loop closure, bundle adjustment, or use better initialization

**Issue**: No camera calibration found
- Solution: Run camera calibration first or use default parameters

## 📚 References

- ATE metric based on TUM RGB-D benchmark
- Feature tracking follows ORB-SLAM methodology
- FPS profiling for real-time system evaluation
