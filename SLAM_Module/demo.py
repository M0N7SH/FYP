#!/usr/bin/env python3
"""
Demo script for Smart Spectacles Navigation System
Shows basic functionality without full GUI
"""

import cv2
import numpy as np
import sys
import os
import time

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from navigation.navigation_system import NavigationSystem
from utils.camera_calibration import CameraCalibrator

def run_demo():
    """Run a simple demo of the navigation system"""
    print("Smart Spectacles Navigation System - Demo")
    print("=" * 40)
    
    # Initialize camera
    print("Initializing camera...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot access camera")
        return False
    
    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Get camera calibration
    print("Loading camera calibration...")
    camera_matrix, dist_coeffs = CameraCalibrator.get_default_calibration(640, 480)
    
    # Initialize navigation system
    print("Initializing navigation system...")
    nav_system = NavigationSystem(camera_matrix, dist_coeffs)
    
    print("\nDemo Controls:")
    print("- Press '1' to search for a person")
    print("- Press '2' to search for a chair") 
    print("- Press '3' to search for a bottle")
    print("- Press 'c' to clear target")
    print("- Press 'q' to quit")
    print("- Press 's' to show system status")
    print("\nStarting demo... (Voice guidance enabled)")
    
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error reading frame")
                break
            
            # Process frame through navigation system
            annotated_frame, nav_state = nav_system.process_frame(frame)
            
            # Add demo info overlay
            cv2.putText(annotated_frame, "Smart Spectacles Navigation Demo", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Show FPS
            frame_count += 1
            elapsed = time.time() - start_time
            if elapsed > 0:
                fps = frame_count / elapsed
                cv2.putText(annotated_frame, f"FPS: {fps:.1f}", 
                           (10, annotated_frame.shape[0] - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Display frame
            cv2.imshow('Smart Spectacles Navigation Demo', annotated_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('1'):
                nav_system.set_target_object('person')
                print("Target set: person")
            elif key == ord('2'):
                nav_system.set_target_object('chair')
                print("Target set: chair")
            elif key == ord('3'):
                nav_system.set_target_object('bottle')
                print("Target set: bottle")
            elif key == ord('c'):
                nav_system.clear_target()
                print("Target cleared")
            elif key == ord('s'):
                status = nav_system.get_system_status()
                print(f"\nSystem Status:")
                print(f"  Mode: {status['navigation_mode']}")
                print(f"  Target: {status['target_object']}")
                print(f"  SLAM: {status['slam_status']}")
                print(f"  Map Points: {status['map_points']}")
                print(f"  Detections: {status['detections_count']}")
                print(f"  Processing FPS: {status['processing_fps']:.1f}")
    
    except KeyboardInterrupt:
        print("\nDemo interrupted by user")
    
    finally:
        # Cleanup
        print("\nCleaning up...")
        nav_system.shutdown()
        cap.release()
        cv2.destroyAllWindows()
        print("Demo completed!")
    
    return True

def main():
    """Main entry point"""
    try:
        success = run_demo()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"Demo failed with error: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()