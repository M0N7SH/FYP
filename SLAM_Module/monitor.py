#!/usr/bin/env python3
"""
Performance monitoring script for Smart Spectacles Navigation System
"""

import cv2
import numpy as np
import sys
import os
import time
import threading
from collections import deque

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from navigation.navigation_system import NavigationSystem
from utils.camera_calibration import CameraCalibrator

class PerformanceMonitor:
    """Performance monitoring for navigation system"""
    
    def __init__(self):
        self.frame_times = deque(maxlen=100)
        self.processing_times = deque(maxlen=100)
        self.detection_counts = deque(maxlen=100)
        self.map_point_counts = deque(maxlen=100)
        
        self.monitoring = False
        self.monitor_thread = None
        
    def start_monitoring(self):
        """Start performance monitoring"""
        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()
        
    def stop_monitoring(self):
        """Stop performance monitoring"""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=1.0)
    
    def update_metrics(self, frame_time, processing_time, detection_count, map_points):
        """Update performance metrics"""
        self.frame_times.append(frame_time)
        self.processing_times.append(processing_time)
        self.detection_counts.append(detection_count)
        self.map_point_counts.append(map_points)
    
    def _monitor_loop(self):
        """Performance monitoring loop"""
        while self.monitoring:
            time.sleep(5.0)  # Update every 5 seconds
            self._print_stats()
    
    def _print_stats(self):
        """Print performance statistics"""
        if not self.frame_times:
            return
            
        avg_frame_time = np.mean(self.frame_times)
        avg_processing_time = np.mean(self.processing_times)
        avg_detections = np.mean(self.detection_counts)
        current_map_points = self.map_point_counts[-1] if self.map_point_counts else 0
        
        fps = 1.0 / avg_frame_time if avg_frame_time > 0 else 0
        processing_fps = 1.0 / avg_processing_time if avg_processing_time > 0 else 0
        
        print(f"\n--- Performance Stats ---")
        print(f"Camera FPS: {fps:.1f}")
        print(f"Processing FPS: {processing_fps:.1f}")
        print(f"Avg Processing Time: {avg_processing_time*1000:.1f}ms")
        print(f"Avg Detections/Frame: {avg_detections:.1f}")
        print(f"Current Map Points: {current_map_points}")
        print(f"CPU Usage: {avg_processing_time/avg_frame_time*100:.1f}%")

def run_monitoring_demo():
    """Run navigation system with performance monitoring"""
    print("Smart Spectacles Navigation System - Performance Monitor")
    print("=" * 55)
    
    # Initialize performance monitor
    monitor = PerformanceMonitor()
    
    # Initialize camera
    print("Initializing camera...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot access camera")
        return False
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Get camera calibration
    print("Loading camera calibration...")
    camera_matrix, dist_coeffs = CameraCalibrator.get_default_calibration(640, 480)
    
    # Initialize navigation system
    print("Initializing navigation system...")
    nav_system = NavigationSystem(camera_matrix, dist_coeffs)
    
    # Start monitoring
    monitor.start_monitoring()
    
    print("\nMonitoring Controls:")
    print("- Press '1-5' to set different targets")
    print("- Press 'c' to clear target")
    print("- Press 'r' to reset system")
    print("- Press 'p' to pause/resume")
    print("- Press 'q' to quit")
    print("\nStarting monitoring...")
    
    paused = False
    frame_count = 0
    
    try:
        while True:
            frame_start = time.time()
            
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                processing_start = time.time()
                annotated_frame, nav_state = nav_system.process_frame(frame)
                processing_time = time.time() - processing_start
                
                # Update metrics
                frame_time = time.time() - frame_start
                detection_count = len(nav_state.detections)
                map_points = nav_state.map_points_count
                
                monitor.update_metrics(frame_time, processing_time, detection_count, map_points)
                
                # Add performance overlay
                overlay_y = 60
                cv2.putText(annotated_frame, "Performance Monitor", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                
                if monitor.processing_times:
                    avg_proc_time = np.mean(monitor.processing_times)
                    proc_fps = 1.0 / avg_proc_time if avg_proc_time > 0 else 0
                    cv2.putText(annotated_frame, f"Proc FPS: {proc_fps:.1f}", 
                               (10, overlay_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    overlay_y += 20
                
                cv2.putText(annotated_frame, f"Detections: {detection_count}", 
                           (10, overlay_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                overlay_y += 20
                
                cv2.putText(annotated_frame, f"Map Points: {map_points}", 
                           (10, overlay_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Display frame
                cv2.imshow('Navigation System - Performance Monitor', annotated_frame)
                
                frame_count += 1
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('p'):
                paused = not paused
                status = "paused" if paused else "resumed"
                print(f"System {status}")
            elif key == ord('r'):
                nav_system.reset_system()
                print("System reset")
            elif key == ord('c'):
                nav_system.clear_target()
                print("Target cleared")
            elif key == ord('1'):
                nav_system.set_target_object('person')
                print("Target: person")
            elif key == ord('2'):
                nav_system.set_target_object('chair')
                print("Target: chair")
            elif key == ord('3'):
                nav_system.set_target_object('bottle')
                print("Target: bottle")
            elif key == ord('4'):
                nav_system.set_target_object('cup')
                print("Target: cup")
            elif key == ord('5'):
                nav_system.set_target_object('car')
                print("Target: car")
    
    except KeyboardInterrupt:
        print("\nMonitoring interrupted by user")
    
    finally:
        # Final stats
        print("\n" + "=" * 55)
        print("FINAL PERFORMANCE REPORT")
        print("=" * 55)
        
        if monitor.processing_times:
            avg_proc_time = np.mean(monitor.processing_times)
            min_proc_time = np.min(monitor.processing_times)
            max_proc_time = np.max(monitor.processing_times)
            
            print(f"Total Frames Processed: {frame_count}")
            print(f"Average Processing Time: {avg_proc_time*1000:.1f}ms")
            print(f"Min Processing Time: {min_proc_time*1000:.1f}ms")
            print(f"Max Processing Time: {max_proc_time*1000:.1f}ms")
            print(f"Average Processing FPS: {1.0/avg_proc_time:.1f}")
            
            if monitor.detection_counts:
                avg_detections = np.mean(monitor.detection_counts)
                max_detections = np.max(monitor.detection_counts)
                print(f"Average Detections per Frame: {avg_detections:.1f}")
                print(f"Maximum Detections in Frame: {max_detections}")
            
            if monitor.map_point_counts:
                final_map_points = monitor.map_point_counts[-1]
                max_map_points = np.max(monitor.map_point_counts)
                print(f"Final Map Points: {final_map_points}")
                print(f"Maximum Map Points: {max_map_points}")
        
        # Cleanup
        print("\nCleaning up...")
        monitor.stop_monitoring()
        nav_system.shutdown()
        cap.release()
        cv2.destroyAllWindows()
        print("Monitoring completed!")
    
    return True

def main():
    """Main entry point"""
    try:
        success = run_monitoring_demo()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"Monitoring failed with error: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()