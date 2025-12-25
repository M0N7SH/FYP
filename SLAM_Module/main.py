#!/usr/bin/env python3
"""
Smart Spectacles Navigation System
Main application entry point
"""

import cv2
import numpy as np
import argparse
import yaml
import os
import sys
import logging
from typing import Optional, Dict

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from navigation.navigation_system import NavigationSystem
from utils.camera_calibration import CameraCalibrator

class SmartSpectaclesApp:
    """Main application class for smart spectacles navigation"""
    
    def __init__(self, config_path: str = "src/config/config.yaml"):
        """
        Initialize the application
        
        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        self.config = self._load_config(config_path)
        
        # Setup logging
        self._setup_logging()
        
        # Initialize camera
        self.camera = None
        self.camera_matrix = None
        self.dist_coeffs = None
        
        # Initialize navigation system
        self.nav_system = None
        
        # Application state
        self.running = False
        self.paused = False
        self.last_frame = None
        self.initialized_core = False
        self.initialization_failed = False # New: Track initialization failures
        self.error_message = "" # New: Store error message
        self.force_camera = False # New: Allow reading frames even if SLAM is paused
        
        self.logger = logging.getLogger(__name__)
        
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file"""
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            return config
        except FileNotFoundError:
            print(f"Config file not found: {config_path}")
            return self._default_config()
        except yaml.YAMLError as e:
            print(f"Error parsing config file: {e}")
            return self._default_config()
    
    def _default_config(self) -> Dict:
        """Get default configuration"""
        return {
            'camera': {'device_id': 0, 'width': 640, 'height': 480, 'fps': 30},
            'detection': {'model_path': 'yolov8n.pt', 'confidence_threshold': 0.5},
            'planning': {'safety_distance': 1.0},
            'voice': {'enabled': True, 'rate': 150, 'volume': 0.9},
            'system': {'debug_mode': False, 'log_level': 'INFO'}
        }
    
    def _setup_logging(self):
        """Setup logging configuration"""
        log_level = getattr(logging, self.config.get('system', {}).get('log_level', 'INFO'))
        
        logging.basicConfig(
            level=log_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler('smart_spectacles.log')
            ]
        )
    
    def initialize_camera(self) -> bool:
        """
        Initialize camera and load calibration
        
        Returns:
            True if successful
        """
        try:
            # Open camera
            camera_config = self.config.get('camera', {})
            # Determine source (local camera ID or network stream)
            use_network = camera_config.get('use_network_stream', False)
            source = camera_config.get('stream_url', 0) if use_network else camera_config.get('device_id', 0)
            
            # Protocol Fix: If it's a network stream ending in .mjpg or starting with tcp/http
            if isinstance(source, str):
                # Autocorrect tcp:// to http:// if ffmpeg MJPEG stream is expected
                if source.startswith('tcp://') and source.endswith('.mjpg'):
                    self.logger.warning(f"Protocol correction: changing {source} to http:// equivalent")
                    source = source.replace('tcp://', 'http://')
            
            self.logger.info(f"Opening camera source: {source}")
            self.camera = cv2.VideoCapture(source)
            if not self.camera.isOpened():
                self.logger.error(f"Cannot open camera source: {source}")
                return False
            
            # Set camera properties
            width = camera_config.get('width', 640)
            height = camera_config.get('height', 480)
            fps = camera_config.get('fps', 30)
            
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.camera.set(cv2.CAP_PROP_FPS, fps)
            # Optimization: Set Buffer Size to 1 to prevent lag in network streams
            self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            # Load camera calibration
            calibration_file = camera_config.get('calibration_file', 'camera_calibration.npz')
            
            if os.path.exists(calibration_file):
                try:
                    self.camera_matrix, self.dist_coeffs = CameraCalibrator.load_calibration(calibration_file)
                    self.logger.info(f"Loaded camera calibration from {calibration_file}")
                except Exception as e:
                    self.logger.warning(f"Failed to load calibration: {e}")
                    self.camera_matrix, self.dist_coeffs = CameraCalibrator.get_default_calibration(width, height)
                    self.logger.info("Using default camera calibration")
            else:
                self.camera_matrix, self.dist_coeffs = CameraCalibrator.get_default_calibration(width, height)
                self.logger.info("Using default camera calibration")
            
            self.logger.info("Camera initialized successfully")
            return True
            
        except Exception as e:
            self.error_message = f"Camera initialization failed: {e}"
            self.logger.error(self.error_message)
            self.initialization_failed = True
            return False
    
    def initialize_navigation(self) -> bool:
        """
        Initialize navigation system
        
        Returns:
            True if successful
        """
        try:
            if self.camera_matrix is None or self.dist_coeffs is None:
                self.logger.error("Camera calibration required for navigation system")
                return False
            
            # Create navigation system
            nav_config = {
                'yolo_model': self.config.get('detection', {}).get('model_path', 'yolov8n.pt'),
                'detection_confidence': self.config.get('detection', {}).get('confidence_threshold', 0.5),
                'safety_distance': self.config.get('planning', {}).get('safety_distance', 1.0),
                'voice_rate': self.config.get('voice', {}).get('rate', 150),
                'voice_volume': self.config.get('voice', {}).get('volume', 0.9),
                'guidance_update_interval': 2.0,
                'search_timeout': 15.0
            }
            
            self.nav_system = NavigationSystem(
                self.camera_matrix, 
                self.dist_coeffs, 
                nav_config
            )
            
            self.logger.info("Navigation system initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Navigation system initialization failed: {e}")
            return False
    
    def run(self):
        """Run the main application loop with Warm Start initialization"""
        self.logger.info("Initializing core systems (Warm Start)...")
        if not self.initialize_camera():
            self.initialization_failed = True
            self.logger.error("Camera initialization failed")
            return False
        if not self.initialize_navigation():
            self.initialization_failed = True
            self.logger.error("Navigation initialization failed")
            return False
        self.initialized_core = True
        self.logger.info("Core systems ready. Entering IDLE loop.")
        
        self.running = True
        self.instructions_shown = False
        try:
            while self.running:

                if self.initialized_core and (not self.paused or self.force_camera):
                    ret, frame = self.camera.read()
                    if not ret:
                        self.logger.error("Failed to read frame from camera")
                        break
                    
                    self.last_frame = frame.copy()
                    
                    if not self.paused:
                        if not self.instructions_shown:
                            self._show_instructions()
                            self.instructions_shown = True
                            
                        # Process frame through navigation system (SLAM)
                        annotated_frame, nav_state = self.nav_system.process_frame(frame)
                        
                        # Display frame
                        cv2.imshow('Smart Spectacles Navigation', annotated_frame)
                    else:
                        # Case where camera is active (e.g. for Captioning) but SLAM is paused
                        try: cv2.destroyWindow('Smart Spectacles Navigation') 
                        except: pass
                
                # Handle keyboard input
                # Optimization: 2ms WaitKey for better UI thread stability on Windows
                key = cv2.waitKey(2) & 0xFF
                if not self._handle_keyboard_input(key):
                    break
                    
        except KeyboardInterrupt:
            self.logger.info("Application interrupted by user")
        except Exception as e:
            self.logger.error(f"Application error: {e}")
        finally:
            self._cleanup()
        
        return True
    
    def _show_instructions(self):
        """Display usage instructions"""
        instructions = """
        Smart Spectacles Navigation System
        ==================================
        
        Controls:
        ESC/Q - Quit application
        SPACE - Pause/Resume
        R - Reset navigation system
        S - Save current session
        
        Object Navigation:
        1 - Find person
        2 - Find chair
        3 - Find bottle
        4 - Find cup
        5 - Find car
        C - Clear current target
        
        Voice Controls:
        V - Toggle voice guidance
        + - Increase voice volume
        - - Decrease voice volume
        
        System:
        D - Toggle debug mode
        I - Show system info
        """
        
        print(instructions)
        self.logger.info("Application started - see console for controls")
    
    def _handle_keyboard_input(self, key: int) -> bool:
        """
        Handle keyboard input
        
        Args:
            key: Key code
            
        Returns:
            True to continue, False to exit
        """
        if key == 27 or key == ord('q'):  # ESC or Q
            return False
        
        elif key == ord(' '):  # SPACE - Pause/Resume
            self.paused = not self.paused
            status = "paused" if self.paused else "resumed"
            self.logger.info(f"Application {status}")
        
        elif key == ord('r'):  # R - Reset
            self.nav_system.reset_system()
            self.logger.info("System reset")
        
        elif key == ord('s'):  # S - Save session
            filename = f"session_{int(cv2.getTickCount())}.npz"
            self.nav_system.save_session(filename)
        
        elif key == ord('c'):  # C - Clear target
            self.nav_system.clear_target()
        
        elif key == ord('v'):  # V - Toggle voice
            if self.nav_system.voice_guidance.enabled:
                self.nav_system.voice_guidance.disable_voice()
            else:
                self.nav_system.voice_guidance.enable_voice()
        
        elif key == ord('=') or key == ord('+'):  # Increase volume
            current_volume = self.nav_system.voice_guidance.voice_volume
            new_volume = min(1.0, current_volume + 0.1)
            self.nav_system.voice_guidance.set_voice_properties(volume=new_volume)
            self.logger.info(f"Voice volume: {new_volume:.1f}")
        
        elif key == ord('-'):  # Decrease volume
            current_volume = self.nav_system.voice_guidance.voice_volume
            new_volume = max(0.0, current_volume - 0.1)
            self.nav_system.voice_guidance.set_voice_properties(volume=new_volume)
            self.logger.info(f"Voice volume: {new_volume:.1f}")
        
        elif key == ord('d'):  # D - Toggle debug
            debug_mode = not self.config.get('system', {}).get('debug_mode', False)
            self.config['system']['debug_mode'] = debug_mode
            self.logger.info(f"Debug mode: {debug_mode}")
        
        elif key == ord('i'):  # I - System info
            status = self.nav_system.get_system_status()
            self.logger.info(f"System Status: {status}")
        
        # Object navigation keys
        elif key == ord('1'):
            self.nav_system.set_target_object('person')
        elif key == ord('2'):
            self.nav_system.set_target_object('chair')
        elif key == ord('3'):
            self.nav_system.set_target_object('bottle')
        elif key == ord('4'):
            self.nav_system.set_target_object('cup')
        elif key == ord('5'):
            self.nav_system.set_target_object('car')
        
        return True
    
    def _cleanup(self):
        """Cleanup resources"""
        self.logger.info("Cleaning up resources...")
        
        if self.nav_system:
            # Save session if configured
            if self.config.get('system', {}).get('save_session_on_exit', True):
                try:
                    filename = "final_session.npz"
                    self.nav_system.save_session(filename)
                    self.logger.info(f"Session saved to {filename}")
                except Exception as e:
                    self.logger.error(f"Failed to save session: {e}")
            
            self.nav_system.shutdown()
        
        if self.camera:
            self.camera.release()
        
        cv2.destroyAllWindows()
        self.logger.info("Cleanup completed")

def calibrate_camera(args):
    """Camera calibration mode"""
    calibrator = CameraCalibrator()
    
    if args.calibration_images:
        # Calibrate from images
        camera_matrix, dist_coeffs, error = calibrator.calibrate_from_images(args.calibration_images)
    else:
        # Live calibration
        camera_matrix, dist_coeffs, error = calibrator.calibrate_live(
            camera_id=args.camera_id,
            num_images=args.num_images
        )
    
    # Save calibration
    output_file = args.output or "camera_calibration.npz"
    calibrator.save_calibration(camera_matrix, dist_coeffs, output_file)
    
    print(f"Camera calibration completed!")
    print(f"Reprojection error: {error:.3f}")
    print(f"Calibration saved to: {output_file}")

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Smart Spectacles Navigation System')
    
    # Main application arguments
    parser.add_argument('--config', '-c', default='src/config/config.yaml',
                       help='Configuration file path')
    parser.add_argument('--calibrate', action='store_true',
                       help='Run camera calibration mode')
    parser.add_argument('--stream', action='store_true',
                       help='Use network stream from Raspberry Pi')
    parser.add_argument('--url', 
                       help='URL for network stream (e.g. tcp://192.168.1.100:8888)')
    
    # Calibration arguments
    parser.add_argument('--calibration-images', 
                       help='Folder containing calibration images')
    parser.add_argument('--camera-id', type=int, default=0,
                       help='Camera device ID for live calibration')
    parser.add_argument('--num-images', type=int, default=20,
                       help='Number of images for live calibration')
    parser.add_argument('--output', '-o',
                       help='Output calibration file')
    
    args = parser.parse_args()
    
    if args.calibrate:
        # Run calibration mode
        calibrate_camera(args)
    else:
        # Run main application
        app = SmartSpectaclesApp(args.config)
        
        # Override config with command line arguments if provided
        if args.stream:
            app.config['camera']['use_network_stream'] = True
        if args.url:
            app.config['camera']['stream_url'] = args.url
            app.config['camera']['use_network_stream'] = True
            
        success = app.run()
        sys.exit(0 if success else 1)

if __name__ == '__main__':
    main()