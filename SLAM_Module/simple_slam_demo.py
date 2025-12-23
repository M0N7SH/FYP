#!/usr/bin/env python3
"""
Simple SLAM + Person Detection Demo
10 seconds of SLAM mapping followed by person detection with voice guidance
"""

import cv2
import numpy as np
import sys
import os
import time

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from navigation.slam.visual_slam import VisualSLAM
from navigation.object_detection.detector import ObjectDetector
from navigation.guidance.voice_guidance import VoiceGuidance
from utils.camera_calibration import CameraCalibrator

def run_simple_demo():
    """Run a simple SLAM + person detection demo"""
    
    print("🎯 Simple SLAM + Person Detection Demo")
    print("=" * 40)
    
    # Initialize camera
    print("📷 Initializing camera...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot access camera")
        return False
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Initialize components
    print("🧠 Initializing system components...")
    camera_matrix, dist_coeffs = CameraCalibrator.get_default_calibration(640, 480)
    
    slam = VisualSLAM(camera_matrix, dist_coeffs)
    detector = ObjectDetector()
    voice = VoiceGuidance()
    
    print("\n🚀 Demo Sequence:")
    print("Phase 1: SLAM Mapping (10 seconds)")
    print("Phase 2: Person Detection with Voice Guidance")
    print("Press 'q' to quit\n")
    
    # Phase 1: SLAM Mapping
    print("🗺️  PHASE 1: SLAM MAPPING")
    voice.announce_status("Starting SLAM mapping phase. Move the camera around.", priority=2)
    
    start_time = time.time()
    slam_duration = 10.0
    
    while time.time() - start_time < slam_duration:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Process SLAM
        pose, slam_frame = slam.process_frame(frame, time.time())
        
        # Add overlay
        remaining = slam_duration - (time.time() - start_time)
        cv2.putText(slam_frame, f"SLAM Mapping: {remaining:.1f}s", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(slam_frame, "Move camera around!", 
                   (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Show map statistics
        map_points = len(slam.get_map_points())
        keyframes = len(slam.keyframes)
        cv2.putText(slam_frame, f"Map Points: {map_points}", 
                   (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(slam_frame, f"Keyframes: {keyframes}", 
                   (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        cv2.imshow('Simple SLAM + Person Demo', slam_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Demo stopped by user")
            cleanup(cap, voice)
            return True
    
    # Phase 2: Person Detection
    print("\n👤 PHASE 2: PERSON DETECTION")
    map_points = len(slam.get_map_points())
    keyframes = len(slam.keyframes)
    print(f"SLAM Complete! Map: {map_points} points, {keyframes} keyframes")
    
    voice.announce_status("SLAM mapping complete. Now detecting people. Stand in front of the camera.", priority=2)
    
    detection_start = time.time()
    person_found = False
    total_detections = 0
    
    while time.time() - detection_start < 20.0:  # 20 seconds for detection
        ret, frame = cap.read()
        if not ret:
            break
        
        # Continue SLAM tracking
        pose, slam_frame = slam.process_frame(frame, time.time())
        
        # Detect objects
        detections = detector.detect_objects(frame, camera_matrix)
        total_detections += len(detections)
        
        # Annotate with detections
        annotated_frame = detector.annotate_frame(slam_frame, detections)
        
        # Check for people
        people = [d for d in detections if d.class_name == 'person']
        
        if people and not person_found:
            person_found = True
            best_person = max(people, key=lambda d: d.confidence)
            print(f"✅ Person detected! Confidence: {best_person.confidence:.2f}")
            
            if best_person.distance:
                print(f"   Distance: {best_person.distance:.1f}m")
                voice.announce_target_found('person', 'ahead', best_person.distance)
            else:
                voice.announce_target_found('person', 'ahead', 2.0)
        
        # Add detection overlay
        detection_time = time.time() - detection_start
        cv2.putText(annotated_frame, "PERSON DETECTION ACTIVE", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Detection Time: {detection_time:.1f}s", 
                   (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        if people:
            cv2.putText(annotated_frame, f"People Found: {len(people)}", 
                       (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Announce periodically
            if int(detection_time) % 5 == 0 and detection_time > 1:
                voice.announce_navigation({
                    'instruction': f"I can see {len(people)} person{'s' if len(people) > 1 else ''} in front of you",
                    'distance': people[0].distance if people[0].distance else 2.0
                })
        else:
            cv2.putText(annotated_frame, "Searching for people...", 
                       (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        cv2.putText(annotated_frame, f"Total Objects: {len(detections)}", 
                   (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow('Simple SLAM + Person Demo', annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Demo completion
    print("\n🎉 Demo Complete!")
    voice.announce_status("Demo completed. Thank you for trying the smart spectacles system!", priority=2)
    
    # Final statistics
    final_map_points = len(slam.get_map_points())
    final_keyframes = len(slam.keyframes)
    
    print(f"\n📊 Final Results:")
    print(f"   - SLAM Map Points: {final_map_points}")
    print(f"   - SLAM Keyframes: {final_keyframes}")
    print(f"   - Person Found: {'Yes' if person_found else 'No'}")
    print(f"   - Total Object Detections: {total_detections}")
    
    # Wait for voice to finish
    time.sleep(3)
    
    cleanup(cap, voice)
    print("✅ Demo completed successfully!")
    return True

def cleanup(cap, voice):
    """Cleanup resources"""
    cap.release()
    cv2.destroyAllWindows()
    voice.shutdown()

def main():
    """Main entry point"""
    try:
        success = run_simple_demo()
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