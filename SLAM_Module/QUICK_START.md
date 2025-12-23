# SLAM Evaluation - Quick Start Guide

## 🚀 Run Evaluation Now

### Option 1: Quick Test (Recommended First)
```bash
python quick_slam_eval.py
```
**What it does**: Tests the evaluation framework with mock data  
**Time**: ~3 seconds  
**Output**: Tabular results for all 4 metrics

### Option 2: Full Evaluation with Your SLAM
```bash
python evaluate_slam.py
```
**What it does**: Evaluates your actual SLAM system  
**Input**: Video file (`test_video.mp4`) or webcam  
**Output**: Results + plots + detailed report

### Option 3: Synthetic Data Test
```bash
python test_slam_evaluation.py
```
**What it does**: Full evaluation with synthetic video frames  
**Time**: ~30 seconds  
**Output**: Complete evaluation with ground truth comparison

---

## 📊 What You Get

### All 4 Metrics in Tables:

1. **✔️ ATE (Loop-closure Drift Error)**
   - Mean, Median, RMSE, Std Dev, Min, Max

2. **✔️ Feature Tracking Stability (%)**
   - Mean, Median, Min, Max stability percentages

3. **✔️ Map Distance Accuracy Error**
   - Absolute error, Relative error, RMSE, Total distances

4. **✔️ FPS (Frame Rate) Profiling**
   - Mean, Median, Min, Max FPS, Frame times

### Example Output:
```
[FPS] Frame Rate Profiling
--------------------------------------------------------------------------------
+------------------+----------+
| Metric           | Value    |
+==================+==========+
| Mean FPS         | 34.78    |
| Median FPS       | 34.59    |
| Min FPS          | 24.22    |
| Max FPS          | 48.10    |
| Mean Frame Time  | 28.85 ms |
| Frames Processed | 100      |
+------------------+----------+
```

---

## 📁 Files You'll Get

After running evaluation:
- `slam_evaluation_results.txt` - Detailed metrics report
- `slam_evaluation_plots.png` - 4-panel visualization graphs

---

## 🔧 Installation

If you haven't installed dependencies:
```bash
pip install tabulate
```

For full SLAM evaluation:
```bash
pip install -r requirements.txt
```

---

## 📚 Documentation

- **SLAM_EVALUATION_GUIDE.md** - Complete usage guide
- **EVALUATION_SUMMARY.md** - Implementation details
- **This file** - Quick start reference

---

## 💡 Tips

- Start with `quick_slam_eval.py` to verify everything works
- Use `evaluate_slam.py` for real SLAM testing
- Check generated plots for visual analysis
- Compare metrics against benchmarks in the guide

---

## ✅ Verification Checklist

- [x] ATE metric implemented
- [x] Feature Tracking Stability implemented
- [x] Map Distance Accuracy implemented
- [x] FPS Profiling implemented
- [x] Tabular output working
- [x] All dependencies installed
- [x] Test script runs successfully

**Status**: Ready to use! 🎉
