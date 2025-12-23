import cv2
import numpy as np
import glob
import os
from typing import Tuple, Optional, List
import logging

class CameraCalibrator:
    """Camera calibration utility for smart spectacles"""
    
    def __init__(self, checkerboard_size: Tuple[int, int] = (9, 6)):
        """
        Initialize camera calibrator
        
        Args:
            checkerboard_size: Size of checkerboard pattern (width, height)
        """
        self.checkerboard_size = checkerboard_size
        self.square_size = 1.0  # Size of checkerboard squares in real units
        
        # Prepare object points
        self.objp = np.zeros((checkerboard_size[0] * checkerboard_size[1], 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:checkerboard_size[0], 0:checkerboard_size[1]].T.reshape(-1, 2)
        self.objp *= self.square_size
        
        # Arrays to store object points and image points
        self.objpoints = []  # 3D points in real world space
        self.imgpoints = []  # 2D points in image plane
        
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def calibrate_from_images(self, image_folder: str) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Calibrate camera from checkerboard images
        
        Args:
            image_folder: Folder containing calibration images
            
        Returns:
            Tuple of (camera_matrix, dist_coeffs, reprojection_error)
        """
        # Get list of calibration images
        image_paths = glob.glob(os.path.join(image_folder, '*.jpg'))
        image_paths.extend(glob.glob(os.path.join(image_folder, '*.png')))
        
        if not image_paths:
            raise ValueError(f"No calibration images found in {image_folder}")
        
        self.logger.info(f"Found {len(image_paths)} calibration images")
        
        # Process each image
        valid_images = 0
        for image_path in image_paths:
            img = cv2.imread(image_path)
            if img is None:
                continue
                
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Find checkerboard corners
            ret, corners = cv2.findChessboardCorners(gray, self.checkerboard_size, None)
            
            if ret:
                self.objpoints.append(self.objp)
                
                # Refine corner positions
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                self.imgpoints.append(corners_refined)
                
                valid_images += 1
                self.logger.info(f"Processed {os.path.basename(image_path)}")
            else:
                self.logger.warning(f"Checkerboard not found in {os.path.basename(image_path)}")
        
        if valid_images < 10:
            raise ValueError(f"Insufficient valid images for calibration: {valid_images}")
        
        self.logger.info(f"Using {valid_images} images for calibration")
        
        # Perform calibration
        img_shape = gray.shape[::-1]  # (width, height)
        ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
            self.objpoints, self.imgpoints, img_shape, None, None
        )
        
        # Calculate reprojection error
        total_error = 0
        for i in range(len(self.objpoints)):
            imgpoints_proj, _ = cv2.projectPoints(
                self.objpoints[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs
            )
            error = cv2.norm(self.imgpoints[i], imgpoints_proj, cv2.NORM_L2) / len(imgpoints_proj)
            total_error += error
        
        mean_error = total_error / len(self.objpoints)
        
        self.logger.info(f"Calibration completed. Mean reprojection error: {mean_error:.3f}")
        
        return camera_matrix, dist_coeffs, mean_error
    
    def calibrate_live(self, camera_id: int = 0, num_images: int = 20) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Calibrate camera using live video feed
        
        Args:
            camera_id: Camera device ID
            num_images: Number of images to capture for calibration
            
        Returns:
            Tuple of (camera_matrix, dist_coeffs, reprojection_error)
        """
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            raise ValueError(f"Cannot open camera {camera_id}")
        
        self.logger.info(f"Starting live calibration. Need {num_images} good images.")
        self.logger.info("Press SPACE to capture image, ESC to exit")
        
        captured_count = 0
        
        while captured_count < num_images:
            ret, frame = cap.read()
            if not ret:
                break
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Find checkerboard corners
            ret_corners, corners = cv2.findChessboardCorners(gray, self.checkerboard_size, None)
            
            # Draw corners if found
            display_frame = frame.copy()
            if ret_corners:
                cv2.drawChessboardCorners(display_frame, self.checkerboard_size, corners, ret_corners)
                cv2.putText(display_frame, f"Pattern found! Press SPACE to capture ({captured_count}/{num_images})",
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(display_frame, "Move checkerboard into view",
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.putText(display_frame, f"Captured: {captured_count}/{num_images}",
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow('Camera Calibration', display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            elif key == 32 and ret_corners:  # SPACE
                # Capture this image for calibration
                self.objpoints.append(self.objp)
                
                # Refine corner positions
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                self.imgpoints.append(corners_refined)
                
                captured_count += 1
                self.logger.info(f"Captured image {captured_count}/{num_images}")
        
        cap.release()
        cv2.destroyAllWindows()
        
        if captured_count < 10:
            raise ValueError(f"Insufficient images captured: {captured_count}")
        
        # Perform calibration
        img_shape = gray.shape[::-1]  # (width, height)
        ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
            self.objpoints, self.imgpoints, img_shape, None, None
        )
        
        # Calculate reprojection error
        total_error = 0
        for i in range(len(self.objpoints)):
            imgpoints_proj, _ = cv2.projectPoints(
                self.objpoints[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs
            )
            error = cv2.norm(self.imgpoints[i], imgpoints_proj, cv2.NORM_L2) / len(imgpoints_proj)
            total_error += error
        
        mean_error = total_error / len(self.objpoints)
        
        self.logger.info(f"Live calibration completed. Mean reprojection error: {mean_error:.3f}")
        
        return camera_matrix, dist_coeffs, mean_error
    
    def save_calibration(self, camera_matrix: np.ndarray, dist_coeffs: np.ndarray, 
                        filename: str = "camera_calibration.npz"):
        """
        Save calibration parameters to file
        
        Args:
            camera_matrix: Camera intrinsic matrix
            dist_coeffs: Distortion coefficients
            filename: Output filename
        """
        np.savez(filename, 
                camera_matrix=camera_matrix, 
                dist_coeffs=dist_coeffs,
                image_size=None)  # Will be set when loading
        
        self.logger.info(f"Calibration saved to {filename}")
    
    @staticmethod
    def load_calibration(filename: str = "camera_calibration.npz") -> Tuple[np.ndarray, np.ndarray]:
        """
        Load calibration parameters from file
        
        Args:
            filename: Calibration file
            
        Returns:
            Tuple of (camera_matrix, dist_coeffs)
        """
        if not os.path.exists(filename):
            raise FileNotFoundError(f"Calibration file not found: {filename}")
        
        data = np.load(filename)
        return data['camera_matrix'], data['dist_coeffs']
    
    @staticmethod
    def get_default_calibration(image_width: int = 640, image_height: int = 480) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get default calibration parameters for testing
        
        Args:
            image_width: Image width
            image_height: Image height
            
        Returns:
            Tuple of (camera_matrix, dist_coeffs)
        """
        # Approximate parameters for a typical webcam
        fx = fy = image_width * 0.8  # Focal length
        cx = image_width / 2         # Principal point x
        cy = image_height / 2        # Principal point y
        
        camera_matrix = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ], dtype=np.float32)
        
        # Minimal distortion
        dist_coeffs = np.zeros(5, dtype=np.float32)
        
        return camera_matrix, dist_coeffs