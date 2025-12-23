#!/usr/bin/env python3
"""
Complete Navigation Demo with Directional Audio Guidance
SLAM + Person Detection + Path Planning + Voice Navigation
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

class NavigationDemo:
    """Complete navigation demo with all features"""
    
    def __init__(self):
        self.nav_system = None
        self.camera = None
        self.demo_phase = "initializing"
        self.start_time = None
        self.slam_duration = 8.0  # 8 seconds of SLAM
        self.navigation_duration = 25.0  # 25 seconds of navigation
        self.demo_running = True
        
    def initialize_system(self):
        """Initialize the complete navigation system"""
        print("🎯 Complete Navigation Demo with Audio Guidance")
        print("=" * 55)
        
        # Initialize camera
        print("📷 Initializing camera...")
        self.camera = cv2.VideoCapture(0)
        if not self.camera.isOpened():
            print("❌ Cannot access camera")
            return False
        
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.camera.set(cv2.CAP_PROP_FPS, 30)
        
        # Initialize navigation system
        print("🧠 Initializing navigation system...")
        camera_matrix, dist_coeffs = CameraCalibrator.get_default_calibration(640, 480)
        self.nav_system = NavigationSystem(camera_matrix, dist_coeffs)
        
        print("✅ System ready!")
        return True
    
    def run_demo(self):
        """Run the complete navigation demo"""
        if not self.initialize_system():
            return False
        
        print("\n🚀 Demo Phases:")
        print("1. SLAM Mapping (8 seconds) - Move camera around")
        print("2. Person Detection & Navigation (25 seconds)")
        print("3. Audio guidance: 'Move left/right/straight ahead'")
        print("\nControls: 'q' to quit, 'p' to pause/resume, 's' to skip phase")
        
        self.start_time = time.time()
        self.demo_phase = "slam_mapping"
        
        # Start with SLAM mapping
        self.nav_system.voice_guidance.announce_status(
            "Starting navigation demo. First, we'll build a map. Please move the camera around slowly.", 
            priority=2
        )
        
        paused = False
        
        try:
            while self.demo_running:
                current_time = time.time()
                elapsed_time = current_time - self.start_time
                
                if not paused:
                    ret, frame = self.camera.read()
                    if not ret:
                        break
                    
                    # Process frame through navigation system
                    annotated_frame, nav_state = self.nav_system.process_frame(frame)
                    
                    # Update demo phase
                    self._update_demo_phase(elapsed_time)
                    
                    # Add demo overlay
                    annotated_frame = self._add_demo_overlay(annotated_frame, elapsed_time, nav_state)
                    
                    # Display frame
                    cv2.imshow('Complete Navigation Demo', annotated_frame)
                    
                    if self.demo_phase == "completed":
                        break
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n⏹️ Demo stopped by user")
                    break
                elif key == ord('p'):
                    paused = not paused
                    status = "paused" if paused else "resumed"
                    print(f"⏸️ Demo {status}")
                elif key == ord('s'):
                    print("⏭️ Skipping to next phase")
                    self._skip_to_next_phase()
        
        except KeyboardInterrupt:
            print("\n⏹️ Demo interrupted")
        
        finally:
            self._cleanup()
        
        return True
    
    def _update_demo_phase(self, elapsed_time):
        """Update demo phase based on elapsed time"""
        if self.demo_phase == "slam_mapping" and elapsed_time >= self.slam_duration:
            self._start_navigation_phase()
        elif self.demo_phase == "navigation" and elapsed_time >= (self.slam_duration + self.navigation_duration):
            self._complete_demo()
    
    def _start_navigation_phase(self):
        """Start the navigation phase"""
        self.demo_phase = "navigation"
        
        print(f"\n👤 Starting Navigation Phase")
        status = self.nav_system.get_system_status()
        print(f"📊 SLAM Results: {status['map_points']} points, {status['keyframes']} keyframes")
        
        # Set target to person
        self.nav_system.set_target_object('person')
        
        # Announce phase transition
        self.nav_system.voice_guidance.announce_status(
            "Map building complete. Now searching for a person to navigate to. Please stand in front of the camera.", 
            priority=2
        )
    
    def _skip_to_next_phase(self):
        """Skip to next demo phase"""
        if self.demo_phase == "slam_mapping":
            self._start_navigation_phase()
        elif self.demo_phase == "navigation":
            self._complete_demo()
    
    def _complete_demo(self):
        """Complete the demo"""
        self.demo_phase = "completed"
        print("\n🎉 Demo completed!")
        
        # Final statistics
        status = self.nav_system.get_system_status()
        print(f"\n📊 Final Results:")
        print(f"   - Navigation Mode: {status['navigation_mode']}")
        print(f"   - Map Points: {status['map_points']}")
        print(f"   - Keyframes: {status['keyframes']}")
        print(f"   - Processing FPS: {status['processing_fps']:.1f}")
        
        self.nav_system.voice_guidance.announce_status(
            "Navigation demo completed successfully. Thank you for trying the smart spectacles system!", 
            priority=2
        )
    
    def _add_demo_overlay(self, frame, elapsed_time, nav_state):
        """Add comprehensive demo overlay"""
        overlay = frame.copy()
        
        # Demo title
        cv2.putText(overlay, "Complete Navigation Demo", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # Phase indicator
        phase_info = {
            "slam_mapping": ("Phase 1: SLAM Mapping", (0, 165, 255)),
            "navigation": ("Phase 2: Navigation with Audio Guidance", (0, 255, 0)),
            "completed": ("Demo Complete!", (255, 0, 255))
        }
        
        phase_text, phase_color = phase_info.get(self.demo_phase, ("Unknown", (255, 255, 255)))
        cv2.putText(overlay, phase_text, (10, 65), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, phase_color, 2)
        
        # Phase-specific information
        if self.demo_phase == "slam_mapping":
            remaining = max(0, self.slam_duration - elapsed_time)
            cv2.putText(overlay, f"Mapping Time: {remaining:.1f}s remaining", 
                       (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # SLAM statistics
            cv2.putText(overlay, f"Map Points: {nav_state.map_points_count}", 
                       (10, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(overlay, f"SLAM Status: {nav_state.tracking_status}", 
                       (10, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Instructions
            cv2.putText(overlay, "Move camera around to build map", 
                       (10, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        elif self.demo_phase == "navigation":
            nav_time = elapsed_time - self.slam_duration
            remaining = max(0, self.navigation_duration - nav_time)
            cv2.putText(overlay, f"Navigation Time: {remaining:.1f}s remaining", 
                       (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Navigation status
            cv2.putText(overlay, f"Target: {nav_state.current_goal or 'Searching...'}", 
                       (10, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(overlay, f"Mode: {self.nav_system.navigation_mode.upper()}", 
                       (10, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Detection information
            people_count = len([d for d in nav_state.detections if d.class_name == 'person'])
            if people_count > 0:
                cv2.putText(overlay, f"People Detected: {people_count}", 
                           (10, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(overlay, "Listen for audio navigation guidance!", 
                           (10, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
            else:
                cv2.putText(overlay, "Stand in front of camera", 
                           (10, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        # Controls
        controls = [
            "Controls: 'q'=quit, 'p'=pause, 's'=skip phase"
        ]
        
        for i, control in enumerate(controls):
            y_pos = overlay.shape[0] - 30 + (i * 20)
            cv2.putText(overlay, control, (10, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        # System status (bottom right)
        status_x = overlay.shape[1] - 250
        cv2.putText(overlay, f"FPS: {self.nav_system.get_system_status()['processing_fps']:.1f}", 
                   (status_x, overlay.shape[0] - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(overlay, f"Detections: {len(nav_state.detections)}", 
                   (status_x, overlay.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(overlay, f"Voice: {'ON' if self.nav_system.voice_guidance.enabled else 'OFF'}", 
                   (status_x, overlay.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return overlay
    
    def _cleanup(self):
        """Cleanup resources"""
        print("\n🧹 Cleaning up...")
        
        if self.nav_system:
            # Wait for final voice message
            time.sleep(3)
            self.nav_system.shutdown()
        
        if self.camera:
            self.camera.release()
        
        cv2.destroyAllWindows()
        print("✅ Cleanup completed!")

def main():
    """Main entry point"""
    try:
        demo = NavigationDemo()
        success = demo.run_demo()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()