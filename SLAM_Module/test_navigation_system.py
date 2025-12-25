#!/usr/bin/env python3
"""
Test script for isolated navigation verification.
Sets target to 'person' immediately and checks SLAM + YOLOE + Audio.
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

def main():
    print("🚀 Isolated Navigation System Test")
    print("=" * 40)
    
    # Initialize camera
    print("📷 Initializing camera...")
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("❌ Cannot access camera")
        return
    
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Initialize navigation system
    print("🧠 Initializing navigation system (YOLOE + SLAM)...")
    camera_matrix, dist_coeffs = CameraCalibrator.get_default_calibration(640, 480)
    nav_system = NavigationSystem(camera_matrix, dist_coeffs)
    
    # Set target immediately
    target = "person"
    print(f"🎯 Setting target to: {target}")
    nav_system.set_target_object(target)
    
    print("\nStarting processing loop. Press 'q' to quit.")
    
    try:
        while True:
            ret, frame = camera.read()
            if not ret:
                break
                
            # Process frame
            annotated_frame, nav_state = nav_system.process_frame(frame)
            
            # Show debug info on frame
            cv2.putText(annotated_frame, f"Mode: {nav_system.navigation_mode}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"Target: {nav_system.target_object}", (10, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Show frame
            cv2.imshow('Navigation Test', annotated_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Cleanup complete.")

if __name__ == "__main__":
    main()
