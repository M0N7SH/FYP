#!/usr/bin/env python3
"""
Quick SLAM + Person Navigation Demo
Simple 10-second SLAM followed by person detection and voice guidance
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

def run_quick_demo():
    """Run a quick 10-second SLAM + person navigation demo"""
    
    print("🎯 Quick SLAM + Person Navigation Demo")
    print("=" * 40)
    
    # Initialize camera
    print("📷 Initializing camera...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot access camera")
        return False
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Initialize navigation system
    print("🧠 Initializing navigation system...")
    camera_matrix, dist_coeffs = CameraCalibrator.get_default_calibration(640, 480)
    nav_system = NavigationSystem(camera_matrix, dist_coeffs)
    
    print("\n🚀 Starting Demo Sequence:")
    print("Phase 1: SLAM Mapping (10 seconds) - Move camera around!")
    print("Phase 2: Person Navigation - Stand in front of camera!")
    print("Press 'q' to quit anytime\n")
    
    # Phase 1: SLAM Mapping (10 seconds)
    print("🗺️  PHASE 1: SLAM MAPPING")
    nav_system.voice_guidance.announce_status(
        "Starting SLAM mapping. Please move the camera around to build a map.", 
        priority=2
    )
    
    start_time = time.time()
    slam_duration = 10.0
    
    while time.time() - start_time < slam_duration:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Process frame for SLAM
        annotated_frame, nav_state = nav_system.process_frame(frame)
        
        # Add countdown overlay
        remaining = slam_duration - (time.time() - start_time)
        cv2.putText(annotated_frame, f"SLAM Mapping: {remaining:.1f}s remaining", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(annotated_frame, "Move camera around to build map!", 
                   (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(annotated_frame, f"Map Points: {nav_state.map_points_count}", 
                   (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        cv2.imshow('Quick Demo - SLAM + Person Navigation', annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Demo stopped by user")
            cap.release()
            cv2.destroyAllWindows()
            nav_system.shutdown()
            return True
    
    # Phase 2: Person Navigation
    print("\n👤 PHASE 2: PERSON NAVIGATION")
    status = nav_system.get_system_status()
    print(f"SLAM Complete! Built map with {status['map_points']} points and {status['keyframes']} keyframes")
    
    # Set target to person
    nav_system.set_target_object('person')
    nav_system.voice_guidance.announce_status(
        "SLAM mapping complete. Now searching for a person to navigate to. Please stand in front of the camera.", 
        priority=2
    )
    
    navigation_start = time.time()
    person_found = False
    
    while time.time() - navigation_start < 30.0:  # 30 seconds max for navigation
        ret, frame = cap.read()
        if not ret:
            break
        
        # Process frame for navigation
        annotated_frame, nav_state = nav_system.process_frame(frame)
        
        # Check if person is detected
        person_detections = [d for d in nav_state.detections if d.class_name == 'person']
        
        if person_detections and not person_found:
            person_found = True
            best_person = max(person_detections, key=lambda d: d.confidence)
            print(f"✅ Person detected! Confidence: {best_person.confidence:.2f}, Distance: {best_person.distance:.1f}m")
        
        # Add navigation overlay
        nav_time = time.time() - navigation_start
        cv2.putText(annotated_frame, "PERSON NAVIGATION ACTIVE", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Navigation Time: {nav_time:.1f}s", 
                   (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        if person_detections:
            cv2.putText(annotated_frame, f"Person Found! Count: {len(person_detections)}", 
                       (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv2.putText(annotated_frame, "Searching for person...", 
                       (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        cv2.putText(annotated_frame, "Stand in front of camera!", 
                   (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow('Quick Demo - SLAM + Person Navigation', annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Demo completion
    print("\n🎉 Demo Complete!")
    nav_system.voice_guidance.announce_status(
        "Demo completed successfully. Thank you for trying the smart spectacles navigation system!", 
        priority=2
    )
    
    # Final statistics
    final_status = nav_system.get_system_status()
    print(f"\n📊 Final Results:")
    print(f"   - SLAM Status: {final_status['slam_status']}")
    print(f"   - Total Map Points: {final_status['map_points']}")
    print(f"   - Total Keyframes: {final_status['keyframes']}")
    print(f"   - Person Found: {'Yes' if person_found else 'No'}")
    print(f"   - Processing FPS: {final_status['processing_fps']:.1f}")
    
    # Wait for voice to finish
    time.sleep(3)
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    nav_system.shutdown()
    
    print("✅ Demo completed successfully!")
    return True

def main():
    """Main entry point"""
    try:
        success = run_quick_demo()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n⏹️ Demo interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()