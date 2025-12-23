#!/usr/bin/env python3
"""
Directional Navigation Demo
SLAM + Person Detection + Directional Audio Guidance
Focus on "Move left/right/straight ahead" voice commands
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

class DirectionalNavigationDemo:
    """Demo focusing on directional audio guidance"""
    
    def __init__(self):
        self.slam = None
        self.detector = None
        self.voice = None
        self.camera = None
        self.camera_matrix = None
        self.dist_coeffs = None
        
        # Demo state
        self.demo_phase = "slam_mapping"
        self.start_time = None
        self.slam_duration = 8.0
        self.last_guidance_time = 0
        self.guidance_interval = 2.5  # seconds between guidance
        
    def initialize_system(self):
        """Initialize all components"""
        print("🎯 Directional Navigation Demo")
        print("=" * 40)
        
        # Initialize camera
        print("📷 Initializing camera...")
        self.camera = cv2.VideoCapture(0)
        if not self.camera.isOpened():
            print("❌ Cannot access camera")
            return False
        
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Initialize components
        print("🧠 Initializing navigation components...")
        self.camera_matrix, self.dist_coeffs = CameraCalibrator.get_default_calibration(640, 480)
        
        self.slam = VisualSLAM(self.camera_matrix, self.dist_coeffs)
        self.detector = ObjectDetector()
        self.voice = VoiceGuidance()
        
        print("✅ System ready!")
        return True
    
    def run_demo(self):
        """Run the directional navigation demo"""
        if not self.initialize_system():
            return False
        
        print("\n🚀 Demo Sequence:")
        print("1. SLAM Mapping (8 seconds)")
        print("2. Person Detection with Directional Guidance")
        print("3. Listen for: 'Turn left', 'Turn right', 'Move forward', etc.")
        print("\nControls: 'q' to quit, 's' to skip SLAM phase")
        
        self.start_time = time.time()
        
        # Start demo
        self.voice.announce_status(
            "Starting directional navigation demo. First, building a map of your environment.", 
            priority=2
        )
        
        try:
            while True:
                ret, frame = self.camera.read()
                if not ret:
                    break
                
                current_time = time.time()
                elapsed_time = current_time - self.start_time
                
                # Process SLAM
                pose, slam_frame = self.slam.process_frame(frame, current_time)
                
                # Update demo phase
                if self.demo_phase == "slam_mapping" and elapsed_time >= self.slam_duration:
                    self._start_navigation_phase()
                
                # Process detections in navigation phase
                if self.demo_phase == "navigation":
                    detections = self.detector.detect_objects(frame, self.camera_matrix)
                    slam_frame = self.detector.annotate_frame(slam_frame, detections)
                    
                    # Provide directional guidance
                    self._provide_directional_guidance(detections, current_time)
                
                # Add demo overlay
                annotated_frame = self._add_demo_overlay(slam_frame, elapsed_time)
                
                # Display frame
                cv2.imshow('Directional Navigation Demo', annotated_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s') and self.demo_phase == "slam_mapping":
                    print("⏭️ Skipping to navigation phase")
                    self._start_navigation_phase()
        
        except KeyboardInterrupt:
            print("\n⏹️ Demo interrupted")
        
        finally:
            self._cleanup()
        
        return True
    
    def _start_navigation_phase(self):
        """Start the navigation phase"""
        self.demo_phase = "navigation"
        
        print(f"\n👤 Starting Directional Navigation")
        map_points = len(self.slam.get_map_points())
        keyframes = len(self.slam.keyframes)
        print(f"📊 SLAM Complete: {map_points} points, {keyframes} keyframes")
        
        self.voice.announce_status(
            "Map complete. Now I'll guide you to any person I detect. Stand in front of the camera and I'll tell you which way to turn.", 
            priority=2
        )
    
    def _provide_directional_guidance(self, detections, current_time):
        """Provide directional guidance based on person detection"""
        # Find people in detections
        people = [d for d in detections if d.class_name == 'person']
        
        if not people:
            # No person detected - provide search guidance
            if current_time - self.last_guidance_time > self.guidance_interval * 2:  # Less frequent when searching
                self.voice.announce_status("I don't see anyone. Please move the camera to look around.", priority=1)
                self.last_guidance_time = current_time
            return
        
        # Get the best person detection
        best_person = max(people, key=lambda d: d.confidence)
        
        # Only provide guidance at intervals
        if current_time - self.last_guidance_time < self.guidance_interval:
            return
        
        # Calculate directional guidance
        direction_info = self._get_detailed_direction(best_person)
        distance = best_person.distance or 2.0
        
        # Provide natural directional guidance
        self._announce_directional_guidance(direction_info, distance)
        self.last_guidance_time = current_time
    
    def _get_detailed_direction(self, detection):
        """Get detailed directional information"""
        x1, y1, x2, y2 = detection.bbox
        center_x = (x1 + x2) / 2
        
        # Frame dimensions
        frame_center_x = self.camera_matrix[0, 2]
        frame_width = frame_center_x * 2
        
        # Calculate relative position (-1 to 1)
        relative_x = (center_x - frame_center_x) / (frame_width / 2)
        
        # Determine direction
        if abs(relative_x) < 0.1:  # Very centered
            direction = "straight ahead"
            turn_instruction = "forward"
        elif abs(relative_x) < 0.3:  # Slightly off center
            if relative_x < 0:
                direction = "slightly left"
                turn_instruction = "slightly left"
            else:
                direction = "slightly right"
                turn_instruction = "slightly right"
        elif abs(relative_x) < 0.6:  # Moderately off center
            if relative_x < 0:
                direction = "left"
                turn_instruction = "left"
            else:
                direction = "right"
                turn_instruction = "right"
        else:  # Far off center
            if relative_x < 0:
                direction = "far left"
                turn_instruction = "far left"
            else:
                direction = "far right"
                turn_instruction = "far right"
        
        return {
            'direction': direction,
            'turn_instruction': turn_instruction,
            'relative_x': relative_x,
            'distance': detection.distance
        }
    
    def _announce_directional_guidance(self, direction_info, distance):
        """Announce specific directional guidance"""
        direction = direction_info['direction']
        turn_instruction = direction_info['turn_instruction']
        
        # Create natural guidance based on distance and direction
        if distance < 1.0:
            # Very close
            if direction == "straight ahead":
                guidance = "Perfect! You're facing the person. Take a few steps forward."
            else:
                guidance = f"Almost there! Turn {turn_instruction} to face the person directly."
        
        elif distance < 2.0:
            # Close
            if direction == "straight ahead":
                guidance = "Great! Walk straight ahead towards the person."
            elif "slightly" in direction:
                guidance = f"Good! Turn {turn_instruction} and walk forward."
            else:
                guidance = f"Turn {turn_instruction} to face the person, then walk forward."
        
        elif distance < 4.0:
            # Medium distance
            if direction == "straight ahead":
                guidance = "I see someone ahead of you. Walk forward."
            elif "far" in direction:
                guidance = f"Turn around {turn_instruction.replace('far ', '')}. The person is behind you."
            else:
                guidance = f"Turn {turn_instruction} and walk towards the person."
        
        else:
            # Far distance
            if "far" in direction:
                guidance = f"Turn around {turn_instruction.replace('far ', '')}. I see someone in the distance."
            else:
                guidance = f"Turn {turn_instruction}. There's someone in that direction."
        
        # Add distance information for context
        if distance < 5.0:
            if distance < 1.0:
                distance_info = "very close"
            elif distance < 2.0:
                distance_info = "close"
            else:
                distance_info = f"about {distance:.0f} meters away"
            
            guidance += f" They are {distance_info}."
        
        print(f"🗣️ Guidance: {guidance}")
        self.voice.announce_directional_guidance(direction, distance, "person")
    
    def _add_demo_overlay(self, frame, elapsed_time):
        """Add demo information overlay"""
        overlay = frame.copy()
        
        # Title
        cv2.putText(overlay, "Directional Navigation Demo", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # Phase information
        if self.demo_phase == "slam_mapping":
            remaining = max(0, self.slam_duration - elapsed_time)
            cv2.putText(overlay, f"Phase 1: SLAM Mapping ({remaining:.1f}s)", 
                       (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            cv2.putText(overlay, "Move camera around to build map", 
                       (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # SLAM stats
            map_points = len(self.slam.get_map_points())
            keyframes = len(self.slam.keyframes)
            cv2.putText(overlay, f"Map Points: {map_points}", 
                       (10, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(overlay, f"Keyframes: {keyframes}", 
                       (10, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        else:  # navigation phase
            cv2.putText(overlay, "Phase 2: Directional Navigation", 
                       (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(overlay, "Listen for directional guidance!", 
                       (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.putText(overlay, "Stand in front of camera", 
                       (10, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Controls
        cv2.putText(overlay, "Press 'q' to quit, 's' to skip SLAM", 
                   (10, overlay.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        return overlay
    
    def _cleanup(self):
        """Cleanup resources"""
        print("\n🧹 Cleaning up...")
        
        if self.voice:
            self.voice.announce_status("Directional navigation demo completed. Thank you!", priority=2)
            time.sleep(3)  # Wait for voice
            self.voice.shutdown()
        
        if self.camera:
            self.camera.release()
        
        cv2.destroyAllWindows()
        print("✅ Cleanup completed!")

def main():
    """Main entry point"""
    try:
        demo = DirectionalNavigationDemo()
        success = demo.run_demo()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()