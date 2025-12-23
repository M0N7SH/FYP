"""
Run all SLAM evaluations and generate comprehensive report
"""

import subprocess
import sys
from pathlib import Path


def print_header(text):
    """Print formatted header"""
    print("\n" + "="*80)
    print(f"  {text}")
    print("="*80 + "\n")


def run_evaluation(script_name, description):
    """Run an evaluation script"""
    print_header(description)
    
    if not Path(script_name).exists():
        print(f"❌ Error: {script_name} not found")
        return False
    
    try:
        result = subprocess.run(
            [sys.executable, script_name],
            capture_output=False,
            text=True
        )
        
        if result.returncode == 0:
            print(f"\n✅ {description} completed successfully")
            return True
        else:
            print(f"\n❌ {description} failed with exit code {result.returncode}")
            return False
            
    except Exception as e:
        print(f"\n❌ Error running {script_name}: {e}")
        return False


def main():
    """Run all evaluations"""
    print_header("SLAM EVALUATION SUITE - RUNNING ALL TESTS")
    
    evaluations = [
        ("quick_slam_eval.py", "Quick Framework Test (Mock Data)"),
    ]
    
    # Check if dependencies are available for full evaluation
    try:
        import cv2
        import open3d
        evaluations.append(
            ("test_slam_evaluation.py", "Full Evaluation (Synthetic Data)")
        )
    except ImportError:
        print("⚠️  Note: Some dependencies missing for full evaluation")
        print("   Install with: pip install -r requirements.txt")
        print("   Running available tests only...\n")
    
    results = {}
    
    for script, description in evaluations:
        success = run_evaluation(script, description)
        results[description] = success
    
    # Print summary
    print_header("EVALUATION SUMMARY")
    
    for description, success in results.items():
        status = "✅ PASSED" if success else "❌ FAILED"
        print(f"{status}: {description}")
    
    # Check for generated files
    print("\n" + "-"*80)
    print("Generated Files:")
    print("-"*80)
    
    output_files = [
        "slam_evaluation_results.txt",
        "slam_evaluation_plots.png"
    ]
    
    for filename in output_files:
        if Path(filename).exists():
            print(f"  ✓ {filename}")
        else:
            print(f"  - {filename} (not generated)")
    
    print("\n" + "="*80)
    
    # Overall status
    all_passed = all(results.values())
    if all_passed:
        print("🎉 All evaluations completed successfully!")
    else:
        print("⚠️  Some evaluations failed. Check output above for details.")
    
    print("="*80 + "\n")
    
    # Print next steps
    print("📚 Next Steps:")
    print("  1. Review SLAM_EVALUATION_GUIDE.md for detailed documentation")
    print("  2. Check slam_evaluation_results.txt for detailed metrics")
    print("  3. View slam_evaluation_plots.png for visualizations")
    print("  4. Run 'python evaluate_slam.py' for real SLAM evaluation")
    print()


if __name__ == "__main__":
    main()
