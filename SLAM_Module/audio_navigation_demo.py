#!/usr/bin/env python3
"""
Audio Navigation Demo with Reliable Voice Guidance
SLAM + Person Detection + Reliable Audio Guidance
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
from navigation.guidance.simple_voice import SimpleVoiceGuidance
from utils.camera_calibration import CameraCalibrator

class AudioNavigationDemo:
    """Demo with reliable audio navigation guidance"""
    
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
        self.slam_duration = 6.0  # 6 seconds for SLAM
        self.last_guidance_time = 0
        self.guidance_interval = 3.0  # 3 seconds between guidance
        self.last_search_guidance = 0
        self.search_interval = 8.0  # 8 seconds between search messages
        
    def initialize_system(self):
        """Initialize all components"""
        print("🎯 Audio Navigation Demo with Reliable Voice")
        print("=" * 45)
        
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
        self.voice = SimpleVoiceGuidance(voice_rate=160, voice_volume=1.0)
        
        print("✅ System ready!")
        return True
    
    def run_demo(self):
        """Run the audio navigation demo"""
        if not self.initialize_system():
            return False
        
        print("\n🚀 Demo Sequence:")
        print("1. SLAM Mapping (6 seconds) - Move camera around")
        print("2. Person Detection with Audio Navigation")
        print("3. Listen for clear directional instructions!")
        print("\nControls: 'q' to quit, 's' to skip SLAM, 'v' to toggle voice")
        
        self.start_time = time.time()
        
        # Start demo with audio announcement
        self.voice.announce_status(
            "Starting audio navigation demo. First, I'll build a map. Please move the camera around slowly.", 
            force=True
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
                    
                    # Provide audio guidance
                    self._provide_audio_guidance(detections, current_time)
                
                # Add demo overlay
                annotated_frame = self._add_demo_overlay(slam_frame, elapsed_time)
                
                # Display frame
                cv2.imshow('Audio Navigation Demo', annotated_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s') and self.demo_phase == "slam_mapping":
                    print("⏭️ Skipping to navigation phase")
                    self._start_navigation_phase()
                elif key == ord('v'):
                    if self.voice.enabled:
                        self.voice.disable_voice()
                        print("🔇 Voice disabled")
                    else:
                        self.voice.enable_voice()
                        print("🔊 Voice enabled")
        
        except KeyboardInterrupt:
            print("\n⏹️ Demo interrupted")
        
        finally:
            self._cleanup()
        
        return True
    
    def _start_navigation_phase(self):
        """Start the navigation phase"""
        self.demo_phase = "navigation"
        
        print(f"\n👤 Starting Audio Navigation Phase")
        map_points = len(self.slam.get_map_points())
        keyframes = len(self.slam.keyframes)
        print(f"📊 SLAM Complete: {map_points} points, {keyframes} keyframes")
        
        # Clear audio announcement
        self.voice.announce_status(
            "Map building complete. Now I'll guide you to any person I detect. Stand in front of the camera.", 
            force=True
        )
    
    def _provide_audio_guidance(self, detections, current_time):
        """Provide audio guidance based on person detection"""
        # Find people in detections
        people = [d for d in detections if d.class_name == 'person']
        
        if not people:
            # No person detected - provide search guidance occasionally
            if current_time - self.last_search_guidance > self.search_interval:
                self.voice.announce_search_guidance()
                self.last_search_guidance = current_time
            return
        
        # Get the best person detection
        best_person = max(people, key=lambda d: d.confidence)
        
        # Only provide guidance at intervals
        if current_time - self.last_guidance_time < self.guidance_interval:
            return
        
        # Calculate directional guidance
        direction_info = self._get_detailed_direction(best_person)
        distance = best_person.distance or 2.0
        
        # Announce target found on first detection
        if self.last_guidance_time == 0:  # First detection
            self.voice.announce_target_found(
                best_person.class_name, 
                direction_info['direction'], 
                distance
            )
        else:
            # Provide directional guidance
            self.voice.announce_directional_guidance(
                direction_info['direction'], 
                distance, 
                best_person.class_name
            )
        
        self.last_guidance_time = current_time
        
        # Print guidance for visual feedback
        print(f"🗣️ Audio Guidance: {direction_info['direction']} - {distance:.1f}m")
    
    def _get_detailed_direction(self, detection):
        """Get detailed directional information"""
        x1, y1, x2, y2 = detection.bbox
        center_x = (x1 + x2) / 2
        
        # Frame dimensions
        frame_center_x = self.camera_matrix[0, 2]
        frame_width = frame_center_x * 2
        
        # Calculate relative position (-1 to 1)
        relative_x = (center_x - frame_center_x) / (frame_width / 2)
        
        # Determine direction with clear categories
        if abs(relative_x) < 0.15:  # Very centered (within 15%)
            direction = "straight ahead"
        elif abs(relative_x) < 0.35:  # Slightly off center
            if relative_x < 0:
                direction = "slightly left"
            else:
                direction = "slightly right"
        elif abs(relative_x) < 0.65:  # Moderately off center
            if relative_x < 0:
                direction = "left"
            else:
                direction = "right"
        else:  # Far off center
            if relative_x < 0:
                direction = "far left"
            else:
                direction = "far right"
        
        return {
            'direction': direction,
            'relative_x': relative_x,
            'distance': detection.distance
        }
    
    def _add_demo_overlay(self, frame, elapsed_time):
        """Add demo information overlay"""
        overlay = frame.copy()
        
        # Title
        cv2.putText(overlay, "Audio Navigation Demo", 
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
            cv2.putText(overlay, "Phase 2: Audio Navigation Active", 
                       (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(overlay, "🔊 Listen for directional guidance!", 
                       (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.putText(overlay, "Stand in front of camera for navigation", 
                       (10, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Voice status
        voice_status = "ON" if self.voice.enabled else "OFF"
        voice_color = (0, 255, 0) if self.voice.enabled else (0, 0, 255)
        cv2.putText(overlay, f"Voice: {voice_status}", 
                   (overlay.shape[1] - 120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, voice_color, 2)
        
        # Controls
        controls = [
            "Controls:",
            "'q' = quit",
            "'s' = skip SLAM", 
            "'v' = toggle voice"
        ]
        
        for i, control in enumerate(controls):
            y_pos = overlay.shape[0] - 80 + (i * 15)
            cv2.putText(overlay, control, (10, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        return overlay
    
    def _cleanup(self):
        """Cleanup resources"""
        print("\n🧹 Cleaning up...")
        
        if self.voice:
            self.voice.announce_status("Audio navigation demo completed. Thank you for testing!", force=True)
            time.sleep(3)  # Wait for voice
            self.voice.shutdown()
        
        if self.camera:
            self.camera.release()
        
        cv2.destroyAllWindows()
        print("✅ Cleanup completed!")

def main():
    """Main entry point"""
    try:
        demo = AudioNavigationDemo()
        success = demo.run_demo()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()