#!/usr/bin/env python3
"""
Smart Spectacles SLAM + Person Navigation Demo
Runs SLAM for 10 seconds, then automatically searches for and navigates to a person with voice guidance
"""

import cv2
import numpy as np
import sys
import os
import time
import threading

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from navigation.navigation_system import NavigationSystem
from utils.camera_calibration import CameraCalibrator

class SLAMPersonDemo:
    """Demo class for SLAM initialization followed by person navigation"""
    
    def __init__(self):
        self.nav_system = None
        self.camera = None
        self.demo_phase = "initializing"  # initializing, slam_mapping, person_navigation, completed
        self.start_time = None
        self.slam_duration = 10.0  # 10 seconds of SLAM mapping
        self.demo_running = True
        
    def initialize_system(self):
        """Initialize camera and navigation system"""
        print("🚀 Smart Spectacles SLAM + Person Navigation Demo")
        print("=" * 55)
        
        # Initialize camera
        print("📷 Initializing camera...")
        self.camera = cv2.VideoCapture(0)
        if not self.camera.isOpened():
            print("❌ Error: Cannot access camera")
            return False
        
        # Set camera properties for better performance
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.camera.set(cv2.CAP_PROP_FPS, 30)
        
        # Get camera calibration
        print("🔧 Loading camera calibration...")
        camera_matrix, dist_coeffs = CameraCalibrator.get_default_calibration(640, 480)
        
        # Initialize navigation system
        print("🧠 Initializing navigation system...")
        self.nav_system = NavigationSystem(camera_matrix, dist_coeffs)
        
        print("✅ System initialized successfully!")
        return True
    
    def run_demo(self):
        """Run the complete demo sequence"""
        if not self.initialize_system():
            return False
        
        print("\n🎯 Demo Sequence:")
        print("1. SLAM Mapping Phase (10 seconds)")
        print("2. Person Detection & Navigation")
        print("3. Voice-guided navigation to person")
        print("\nPress 'q' to quit early, 'p' to pause/resume")
        print("Move the camera around to build a good map!")
        
        self.start_time = time.time()
        self.demo_phase = "slam_mapping"
        
        # Announce demo start
        self.nav_system.voice_guidance.announce_status(
            "Starting SLAM mapping phase. Please move the camera around to build a map.", 
            priority=2
        )
        
        frame_count = 0
        paused = False
        
        try:
            while self.demo_running:
                current_time = time.time()
                elapsed_time = current_time - self.start_time
                
                if not paused:
                    # Read frame
                    ret, frame = self.camera.read()
                    if not ret:
                        print("❌ Error reading frame")
                        break
                    
                    # Process frame through navigation system
                    annotated_frame, nav_state = self.nav_system.process_frame(frame)
                    
                    # Update demo phase based on time
                    self._update_demo_phase(elapsed_time)
                    
                    # Add demo-specific overlay
                    annotated_frame = self._add_demo_overlay(annotated_frame, elapsed_time, nav_state)
                    
                    # Display frame
                    cv2.imshow('SLAM + Person Navigation Demo', annotated_frame)
                    
                    frame_count += 1
                    
                    # Check if demo is complete
                    if self.demo_phase == "completed":
                        print("\n🎉 Demo completed successfully!")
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
                    if not paused and self.demo_phase == "person_navigation":
                        self.nav_system.voice_guidance.announce_status(f"Demo {status}")
        
        except KeyboardInterrupt:
            print("\n⏹️ Demo interrupted by user")
        
        finally:
            self._cleanup()
        
        return True
    
    def _update_demo_phase(self, elapsed_time):
        """Update demo phase based on elapsed time"""
        if self.demo_phase == "slam_mapping" and elapsed_time >= self.slam_duration:
            # Transition to person navigation phase
            self.demo_phase = "person_navigation"
            
            print(f"\n🎯 SLAM Mapping Complete! ({elapsed_time:.1f}s)")
            print(f"📊 Map Statistics:")
            status = self.nav_system.get_system_status()
            print(f"   - Keyframes: {status['keyframes']}")
            print(f"   - Map Points: {status['map_points']}")
            print(f"   - Processing FPS: {status['processing_fps']:.1f}")
            
            print("\n👤 Starting Person Navigation Phase...")
            
            # Set target to person
            self.nav_system.set_target_object('person')
            
            # Announce phase transition
            self.nav_system.voice_guidance.announce_status(
                "SLAM mapping complete. Now searching for a person to navigate to.", 
                priority=2
            )
            
            # Start a timer to complete demo after reasonable time
            threading.Timer(30.0, self._complete_demo).start()
    
    def _complete_demo(self):
        """Complete the demo after timeout"""
        if self.demo_phase == "person_navigation":
            self.demo_phase = "completed"
            self.nav_system.voice_guidance.announce_status(
                "Demo time completed. Thank you for trying the navigation system!", 
                priority=2
            )
    
    def _add_demo_overlay(self, frame, elapsed_time, nav_state):
        """Add demo-specific information overlay"""
        overlay = frame.copy()
        
        # Demo title
        cv2.putText(overlay, "SLAM + Person Navigation Demo", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # Phase indicator
        phase_colors = {
            "slam_mapping": (0, 165, 255),      # Orange
            "person_navigation": (0, 255, 0),   # Green
            "completed": (255, 0, 255)          # Magenta
        }
        
        phase_text = {
            "slam_mapping": "Phase 1: SLAM Mapping",
            "person_navigation": "Phase 2: Person Navigation", 
            "completed": "Demo Complete!"
        }
        
        color = phase_colors.get(self.demo_phase, (255, 255, 255))
        text = phase_text.get(self.demo_phase, "Unknown Phase")
        
        cv2.putText(overlay, text, (10, 65), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Time information
        if self.demo_phase == "slam_mapping":
            remaining_time = max(0, self.slam_duration - elapsed_time)
            time_text = f"Mapping Time Remaining: {remaining_time:.1f}s"
            cv2.putText(overlay, time_text, (10, 95), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Progress bar for SLAM phase
            progress = min(1.0, elapsed_time / self.slam_duration)
            bar_width = 300
            bar_height = 20
            bar_x, bar_y = 10, 110
            
            # Background
            cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), 
                         (50, 50, 50), -1)
            
            # Progress
            progress_width = int(bar_width * progress)
            cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + progress_width, bar_y + bar_height), 
                         (0, 165, 255), -1)
            
            # Border
            cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), 
                         (255, 255, 255), 2)
        
        elif self.demo_phase == "person_navigation":
            nav_time = elapsed_time - self.slam_duration
            time_text = f"Navigation Time: {nav_time:.1f}s"
            cv2.putText(overlay, time_text, (10, 95), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Target status
            target_text = f"Target: {nav_state.current_goal or 'None'}"
            cv2.putText(overlay, target_text, (10, 125), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Detection count
            detection_text = f"Detections: {len(nav_state.detections)}"
            cv2.putText(overlay, detection_text, (10, 155), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # SLAM statistics (always show)
        stats_y = overlay.shape[0] - 120
        cv2.putText(overlay, f"SLAM Status: {nav_state.tracking_status}", 
                   (10, stats_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.putText(overlay, f"Map Points: {nav_state.map_points_count}", 
                   (10, stats_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Instructions
        instructions = [
            "Instructions:",
            "- Move camera around during SLAM phase",
            "- Stand in front of camera during navigation",
            "- Press 'q' to quit, 'p' to pause"
        ]
        
        for i, instruction in enumerate(instructions):
            y_pos = overlay.shape[0] - 80 + (i * 15)
            cv2.putText(overlay, instruction, (10, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        return overlay
    
    def _cleanup(self):
        """Cleanup resources"""
        print("\n🧹 Cleaning up resources...")
        
        if self.nav_system:
            # Final announcement
            self.nav_system.voice_guidance.announce_status(
                "Demo session ended. Thank you for using the smart spectacles navigation system!", 
                priority=2
            )
            
            # Wait a moment for voice to complete
            time.sleep(3)
            
            # Get final statistics
            status = self.nav_system.get_system_status()
            print(f"\n📊 Final Statistics:")
            print(f"   - Total Keyframes: {status['keyframes']}")
            print(f"   - Total Map Points: {status['map_points']}")
            print(f"   - Final Processing FPS: {status['processing_fps']:.1f}")
            print(f"   - Navigation Mode: {status['navigation_mode']}")
            
            self.nav_system.shutdown()
        
        if self.camera:
            self.camera.release()
        
        cv2.destroyAllWindows()
        print("✅ Cleanup completed!")

def main():
    """Main entry point"""
    try:
        demo = SLAMPersonDemo()
        success = demo.run_demo()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"❌ Demo failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()