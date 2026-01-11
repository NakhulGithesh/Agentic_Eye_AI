from camera_config import EXTERNAL_CAMERA_ID
import cv2
import mediapipe as mp
import numpy as np
import json
import os
import pyautogui
from scipy.interpolate import Rbf
import time
import math
from collections import deque
from gaze_core import estimate_head_pose, calculate_3d_gaze_vector, project_ray_to_screen

class PreciseEyeTracker:
    def __init__(self):
        # MediaPipe initialization
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        
        # Screen properties
        self.screen_width, self.screen_height = pyautogui.size()
        pyautogui.FAILSAFE = False
        
        # Enhanced calibration points (25 points)
        self.calibration_points = self._generate_calibration_grid()
        
        # Calibration data
        self.calibration_data = None
        self.rbf_interpolator_x = None
        self.rbf_interpolator_y = None
        
    def _generate_calibration_grid(self):
        """Generate a comprehensive 25-point calibration grid"""
        points = []
        for y in [0.05, 0.25, 0.5, 0.75, 0.95]:
            for x in [0.05, 0.25, 0.5, 0.75, 0.95]:
                points.append((x, y))
        return points
    
    def detect_gaze_vector(self, frame):
        """
        Detects 3D gaze vector for calibration.
        Returns projected_gaze (yaw, pitch) and landmarks
        """
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(frame_rgb)
        
        if not results.multi_face_landmarks:
            return None, None
        
        landmarks = results.multi_face_landmarks[0]
        h, w, c = frame.shape
        
        # 1. Estimate Head Pose
        success, rot_vec, trans_vec, cam_matrix, dist_coeffs = estimate_head_pose(landmarks, w, h)
        if not success:
            return None, None
            
        # 2. Calculate 3D Gaze Vector
        gaze_vector_3d = calculate_3d_gaze_vector(landmarks, rot_vec, trans_vec, cam_matrix, dist_coeffs)
        
        # 3. Project to Angles (Yaw, Pitch)
        projected_gaze = project_ray_to_screen(gaze_vector_3d, landmarks)
        
        return projected_gaze, landmarks
    
    def enhanced_calibration(self):
        """Enhanced calibration with Z-Score outlier rejection"""
        print("Starting Enhanced 25-Point Calibration (3D Hybrid Model)...")
        
        cap = cv2.VideoCapture(EXTERNAL_CAMERA_ID)
        if not cap.isOpened():
            raise RuntimeError("Cannot open webcam")
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        calibration_data = {
            "screen_points": [], # Target (0-1)
            "gaze_points": [],   # Input (Projected Slope X, Y)
            "timestamp": time.time()
        }
        
        cv2.namedWindow("Enhanced Calibration", cv2.WINDOW_NORMAL)
        cv2.setWindowProperty("Enhanced Calibration", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        
        blank_img = np.zeros((self.screen_height, self.screen_width, 3), dtype=np.uint8)
        self._show_calibration_instructions(blank_img)
        
        print(f"Calibrating {len(self.calibration_points)} points...")
        
        # Calibration Loop
        for point_idx, (x_pct, y_pct) in enumerate(self.calibration_points):
            x_pos = int(x_pct * self.screen_width)
            y_pos = int(y_pct * self.screen_height)
            
            raw_samples = []
            
            # 1. Warmup (Allow eyes to settle)
            warmup_start = time.time()
            while time.time() - warmup_start < 1.0:
                ret, frame = cap.read()
                if ret:
                    frame = cv2.flip(frame, 1)
                    self._show_calibration_point(blank_img, x_pos, y_pos, point_idx, 0, "Get Ready...")
                if cv2.waitKey(1) & 0xFF == 27:
                    cap.release(); cv2.destroyAllWindows(); return None

            # 2. Collection
            collection_start = time.time()
            while time.time() - collection_start < 2.0: # 2 seconds per point
                ret, frame = cap.read()
                if not ret: continue
                frame = cv2.flip(frame, 1)
                
                projected_gaze, landmarks = self.detect_gaze_vector(frame)
                
                if projected_gaze:
                    raw_samples.append(projected_gaze)
                
                # Update UI
                progress = (time.time() - collection_start) / 2.0
                self._show_calibration_point(blank_img, x_pos, y_pos, point_idx, progress, f"Sampling: {len(raw_samples)}")
                if cv2.waitKey(1) & 0xFF == 27:
                    cap.release(); cv2.destroyAllWindows(); return None
            
            # 3. Z-Score Outlier Rejection
            if len(raw_samples) > 10:
                data = np.array(raw_samples)
                
                # Z-Score for X and Y separately
                mean = np.mean(data, axis=0)
                std = np.std(data, axis=0)
                
                # Avoid division by zero
                std[std == 0] = 1e-6
                
                z_scores = np.abs((data - mean) / std)
                # Keep samples where both X and Y z-scores are < 2.0 (approx 95% confidence)
                mask = (z_scores[:, 0] < 2.0) & (z_scores[:, 1] < 2.0)
                
                clean_data = data[mask]
                
                if len(clean_data) > 5:
                    final_gaze = np.mean(clean_data, axis=0)
                    
                    calibration_data["screen_points"].append([x_pct, y_pct])
                    calibration_data["gaze_points"].append(final_gaze.tolist())
                    print(f"  + Point {point_idx+1}: {len(clean_data)} samples (kept {len(clean_data)/len(data):.0%})")
                else:
                    print(f"  - Point {point_idx+1}: Too noisy.")
            else:
                print(f"  - Point {point_idx+1}: Insufficient data.")
        
        cap.release()
        
        if len(calibration_data["gaze_points"]) >= 15:
            self.save_calibration(calibration_data)
            self._show_calibration_complete(blank_img, len(calibration_data["gaze_points"]))
            return calibration_data
        else:
            self._show_calibration_failed(blank_img)
            return None

    def save_calibration(self, data, filename="precise_calibration.json"):
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Calibration saved to {filename}")

    # UI Helpers (Identical to before, keeping clean)
    def _show_calibration_instructions(self, blank_img):
        img = blank_img.copy()
        text = ["3D HYBRID CALIBRATION", "Look at red dots.", "Keep head steady.", "Press SPACE."]
        y = self.screen_height // 2 - 100
        for line in text:
            cv2.putText(img, line, (self.screen_width//2 - 200, y), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
            y += 50
        cv2.imshow("Enhanced Calibration", img)
        while True:
            k = cv2.waitKey(1)
            if k == 32: break # Space
            elif k == 27: raise KeyboardInterrupt
            
    def _show_calibration_point(self, blank_img, px, py, idx, prog, status):
        img = blank_img.copy()
        cv2.circle(img, (px, py), 15, (0,0,255), -1)
        # Progress arc
        cv2.ellipse(img, (px, py), (25, 25), 0, 0, int(360*prog), (0,255,0), 3)
        cv2.putText(img, status, (px-50, py+50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
        cv2.imshow("Enhanced Calibration", img)

    def _show_calibration_complete(self, blank_img, count):
        img = blank_img.copy()
        cv2.putText(img, "SUCCESS!", (self.screen_width//2-100, self.screen_height//2), cv2.FONT_HERSHEY_SIMPLEX, 2, (0,255,0), 3)
        cv2.imshow("Enhanced Calibration", img)
        cv2.waitKey(2000)
        cv2.destroyAllWindows()

    def _show_calibration_failed(self, blank_img):
        img = blank_img.copy()
        cv2.putText(img, "FAILED", (self.screen_width//2-100, self.screen_height//2), cv2.FONT_HERSHEY_SIMPLEX, 2, (0,0,255), 3)
        cv2.imshow("Enhanced Calibration", img)
        cv2.waitKey(2000)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    PreciseEyeTracker().enhanced_calibration()