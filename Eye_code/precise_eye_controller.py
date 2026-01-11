from camera_config import EXTERNAL_CAMERA_ID
import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time
import json
import os
from pynput import keyboard
from scipy.interpolate import Rbf
import threading
from collections import deque
import math
from gaze_core import KalmanFilter, DwellClicker, estimate_head_pose, calculate_3d_gaze_vector, project_ray_to_screen, get_face_box_points

# Disable PyAutoGUI fail-safe
pyautogui.FAILSAFE = False

class PreciseEyeController:
    def __init__(self):
        # MediaPipe initialization
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True, # Enabled for iris landmarks
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        
        # Screen properties
        self.screen_width, self.screen_height = pyautogui.size()
        
        # Load calibration
        self.calibration_data = None
        self.rbf_interpolator_x = None
        self.rbf_interpolator_y = None
        self.load_calibration()
        
        # Kalman Filters for X and Y coordinates
        self.kf_x = KalmanFilter(process_noise=1e-3, measurement_noise=0.1, error_covariance=1.0)
        self.kf_y = KalmanFilter(process_noise=1e-3, measurement_noise=0.1, error_covariance=1.0)
        
        # Dwell Clicker
        self.dwell_clicker = DwellClicker(radius=30, dwell_time=0.6) # Increased radius slightly for usability
        
        # Control state
        self.paused = False
        self.show_debug = True
        
        # Blink detection (Legacy fallback)
        self.blink_buffer = deque(maxlen=8)
        self.last_blinks = deque(maxlen=3)
        self.blink_threshold = 0.23
        self.blink_cooldown = 0
        
        # Performance monitoring
        self.fps_counter = 0
        self.fps_timer = time.time()
        self.current_fps = 0
        
        # Setup keyboard listener
        self.setup_keyboard_listener()
        
        print("Professional Eye Controller Initialized!")
    
    def setup_keyboard_listener(self):
        """Setup keyboard shortcuts"""
        def on_press(key):
            try:
                if hasattr(key, 'char') and key.char:
                    if key.char.lower() == 'q':
                        return False  # Stop listener
                    elif key.char.lower() == 'r':
                        self.recalibrate()
                    elif key.char.lower() == 'd':
                        self.show_debug = not self.show_debug
                        print(f"Debug display: {'ON' if self.show_debug else 'OFF'}")
                elif key == keyboard.Key.space:
                    self.paused = not self.paused
                    print(f"Eye tracking: {'PAUSED' if self.paused else 'ACTIVE'}")
            except AttributeError:
                pass
            return True
        
        self.keyboard_listener = keyboard.Listener(on_press=on_press)
        self.keyboard_listener.start()
    
    def load_calibration(self, filename="precise_calibration.json"):
        """Load calibration data and build interpolation model"""
        if os.path.exists(filename):
            try:
                with open(filename, 'r') as f:
                    self.calibration_data = json.load(f)
                
                gaze_points = np.array(self.calibration_data["gaze_points"]) 
                screen_points = np.array(self.calibration_data["screen_points"])
                
                if len(gaze_points) < 5:
                    print("Insufficient calibration points found.")
                    return False
                
                self.rbf_interpolator_x = Rbf(
                    gaze_points[:, 0], gaze_points[:, 1], screen_points[:, 0],
                    function='thin_plate', smooth=0.001
                )
                self.rbf_interpolator_y = Rbf(
                    gaze_points[:, 0], gaze_points[:, 1], screen_points[:, 1],
                    function='thin_plate', smooth=0.001
                )
                
                print(f"[+] Calibration loaded: {len(gaze_points)} points")
                return True
            except Exception as e:
                print(f"Error loading calibration: {e}")
        else:
            print("No calibration file found. Please run calibration first.")
        return False
    
    def recalibrate(self):
        """Trigger recalibration"""
        print("Starting recalibration...")
        try:
            from enhanced_calibration import PreciseEyeTracker
            tracker = PreciseEyeTracker()
            calibration_result = tracker.enhanced_calibration()
            if calibration_result:
                tracker.save_calibration()
                self.load_calibration()
                print("[+] Recalibration completed!")
            else:
                print("✗ Recalibration failed.")
        except Exception as e:
            print(f"Recalibration error: {e}")
    
    def detect_3d_gaze(self, frame):
        """
        Detects gaze using 3D geometry.
        """
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(frame_rgb)
        
        if not results.multi_face_landmarks:
            return None, None, None
        
        landmarks = results.multi_face_landmarks[0]
        h, w, c = frame.shape
        
        # 1. Estimate Head Pose
        success, rot_vec, trans_vec, cam_matrix, dist_coeffs = estimate_head_pose(landmarks, w, h)
        
        # 2. Calculate 3D Gaze Vector
        gaze_vector_3d = calculate_3d_gaze_vector(landmarks, rot_vec, trans_vec, cam_matrix, dist_coeffs)
        
        # 3. Project to Virtual Screen Plane
        projected_gaze = project_ray_to_screen(gaze_vector_3d, landmarks)
        
        debug_info = (rot_vec, trans_vec, gaze_vector_3d, cam_matrix, dist_coeffs)
        
        return projected_gaze, landmarks, debug_info
        
    def map_gaze_to_screen(self, projected_gaze):
        """Map projected 3D gaze point to screen coordinates filters"""
        if not self.rbf_interpolator_x or not self.rbf_interpolator_y or projected_gaze is None:
            return None
        
        try:
            # RBF Interpolation (now takes Pitch/Yaw angles as input)
            raw_screen_x = self.rbf_interpolator_x(projected_gaze[0], projected_gaze[1])
            raw_screen_y = self.rbf_interpolator_y(projected_gaze[0], projected_gaze[1])
            
            # Apply Kalman Filter 
            filtered_x = self.kf_x.update((raw_screen_x, raw_screen_x)) 
            filtered_y = self.kf_y.update((raw_screen_y, raw_screen_y))
            
            # Robust clamping strategy:
            # If values are wildly out of bounds (e.g. > 2.0 or < -1.0), it implies bad calibration or face lost.
            # But for "edge of screen" gaze, standard clamping 0-1 is fine.
            
            screen_x = np.clip(filtered_x, 0, 1)
            screen_y = np.clip(filtered_y, 0, 1)
            
            pixel_x = int(screen_x * self.screen_width)
            pixel_y = int(screen_y * self.screen_height)
            
            return (pixel_x, pixel_y)
            
        except Exception as e:
            if self.show_debug:
                print(f"Mapping error: {e}")
            return None
            
    def move_mouse_precise(self, screen_pos):
        """Move mouse to specific position"""
        if not screen_pos or self.paused:
            return

        try:
            pyautogui.moveTo(screen_pos[0], screen_pos[1], duration=0)
        except Exception as e:
            if self.show_debug:
                print(f"Mouse movement error: {e}")
    
    def detect_double_blink(self, landmarks):
        """Precise double blink detection"""
        if not landmarks or self.blink_cooldown > 0:
            if self.blink_cooldown > 0:
                self.blink_cooldown -= 1
            return False
        
        left_eye = [landmarks.landmark[i] for i in [362, 385, 387, 263, 373, 380]]
        right_eye = [landmarks.landmark[i] for i in [33, 160, 158, 133, 153, 144]]
        
        left_ear = self._calculate_ear(left_eye)
        right_ear = self._calculate_ear(right_eye)
        avg_ear = (left_ear + right_ear) / 2.0
        
        self.blink_buffer.append(avg_ear)
        if len(self.blink_buffer) < 6: return False
            
        recent = list(self.blink_buffer)[-6:]
        if (min(recent) < self.blink_threshold and 
            recent[-1] > self.blink_threshold + 0.03):
            
            self.last_blinks.append(time.time())
            if len(self.last_blinks) >= 2:
                diff = self.last_blinks[-1] - self.last_blinks[-2]
                if 0.15 < diff < 0.7:
                    self.last_blinks.clear()
                    self.blink_cooldown = 15
                    return True
        return False

    def _calculate_ear(self, eye_points):
        v1 = math.sqrt((eye_points[1].x - eye_points[5].x)**2 + (eye_points[1].y - eye_points[5].y)**2)
        v2 = math.sqrt((eye_points[2].x - eye_points[4].x)**2 + (eye_points[2].y - eye_points[4].y)**2)
        h = math.sqrt((eye_points[0].x - eye_points[3].x)**2 + (eye_points[0].y - eye_points[3].y)**2)
        return (v1 + v2) / (2.0 * h) if h > 0 else 0.3
    
    def perform_click(self, reason="click"):
        if not self.paused:
            try:
                pyautogui.click()
                print(f"{reason}!")
            except: pass
                
    def draw_3d_viz(self, frame, debug_info, landmarks):
        """Draw 3D face box, axes and gaze"""
        if not debug_info: return frame
        
        rot_vec, trans_vec, gaze_vec, cam_matrix, dist_coeffs = debug_info
        
        # 1. Draw 3D Face Box
        box_points = get_face_box_points()
        imgpts, _ = cv2.projectPoints(box_points, rot_vec, trans_vec, cam_matrix, dist_coeffs)
        imgpts = np.int32(imgpts).reshape(-1, 2)
        
        # Draw box lines (Blue)
        # Front face
        cv2.polylines(frame, [imgpts[:4]], True, (255, 0, 0), 2)
        # Rear face to Front face connections
        for i in range(4):
            cv2.line(frame, tuple(imgpts[i]), tuple(imgpts[i+4]), (255, 0, 0), 1)
        # Rear face
        cv2.polylines(frame, [imgpts[4:]], True, (255, 0, 0), 1)
        
        # 2. Draw Axes (Nose Tip Origin)
        axis_len = 100
        axis_points = np.float32([[axis_len,0,0], [0,axis_len,0], [0,0,axis_len], [0,0,0]]).reshape(-1,3)
        imgpts_axis, _ = cv2.projectPoints(axis_points, rot_vec, trans_vec, cam_matrix, dist_coeffs)
        origin = tuple(np.int32(imgpts_axis[3]).ravel())
        
        cv2.line(frame, origin, tuple(np.int32(imgpts_axis[0]).ravel()), (0, 0, 255), 3) # X - Red
        cv2.line(frame, origin, tuple(np.int32(imgpts_axis[1]).ravel()), (0, 255, 0), 3) # Y - Green
        cv2.line(frame, origin, tuple(np.int32(imgpts_axis[2]).ravel()), (255, 0, 0), 3) # Z - Blue
        
        # 3. Draw Iris Circles (Cyan/Yellow)
        if landmarks:
             # Left Iris (468-472) - Cyan
             l_iris_x = int(landmarks.landmark[468].x * frame.shape[1])
             l_iris_y = int(landmarks.landmark[468].y * frame.shape[0])
             cv2.circle(frame, (l_iris_x, l_iris_y), 4, (255, 255, 0), 2)
             
             # Right Iris (473-477) - Yellow
             r_iris_x = int(landmarks.landmark[473].x * frame.shape[1])
             r_iris_y = int(landmarks.landmark[473].y * frame.shape[0])
             cv2.circle(frame, (r_iris_x, r_iris_y), 4, (0, 255, 255), 2)

        return frame

    def draw_debug_overlay(self, frame, projected_gaze, screen_pos, debug_info, landmarks):
        if not self.show_debug: return frame
        h, w, _ = frame.shape
        
        # Draw 3D Viz
        frame = self.draw_3d_viz(frame, debug_info, landmarks)

        # Dwell Progress
        if self.dwell_clicker.anchor_pos and not self.paused:
             elapsed = time.time() - (self.dwell_clicker.start_time or time.time())
             prog = min(1.0, elapsed / self.dwell_clicker.dwell_time)
             bar_w = 200
             cv2.rectangle(frame, (20, h-40), (20 + int(bar_w * prog), h-20), (0, 255, 255), -1)
             cv2.rectangle(frame, (20, h-40), (20 + bar_w, h-20), (255, 255, 255), 2)
             cv2.putText(frame, "Dwell", (25, h-25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)

        # Status Text
        y_off = 30
        lines = [
            f"FPS: {self.current_fps:.1f}",
            f"Mode: {'PAUSED' if self.paused else 'ACTIVE'}",
            f"Gaze RAW: ({projected_gaze[0]:.2f}, {projected_gaze[1]:.2f})" if projected_gaze else "Gaze: --",
            f"Screen: {screen_pos}" if screen_pos else "Screen: Out of bounds?"
        ]
        
        for line in lines:
            cv2.putText(frame, line, (10, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            y_off += 25
            
        return frame

    def run(self):
        if not self.rbf_interpolator_x:
            print("[-] No calibration found. Run enhanced_calibration.py")
            return
            
        cap = cv2.VideoCapture(EXTERNAL_CAMERA_ID)
        cap.set(3, 1280); cap.set(4, 720) # HD for better pose
        
        cv2.namedWindow("Precise Eye Controller", cv2.WINDOW_NORMAL)
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret: break
                frame = cv2.flip(frame, 1)
                
                # Update FPS
                self.fps_counter += 1
                if time.time() - self.fps_timer >= 1.0:
                    self.current_fps = self.fps_counter; self.fps_counter = 0; self.fps_timer = time.time()
                
                projected_gaze, landmarks, debug_info = self.detect_3d_gaze(frame)
                screen_pos = None
                
                if projected_gaze:
                    screen_pos = self.map_gaze_to_screen(projected_gaze)
                    
                    if screen_pos and not self.paused:
                        self.move_mouse_precise(screen_pos)
                        if self.dwell_clicker.update(screen_pos):
                            self.perform_click("Dwell Click")
                    else:
                        self.dwell_clicker.reset()
                        
                    if self.detect_double_blink(landmarks):
                         self.perform_click("Double Blink")
                else:
                    self.dwell_clicker.reset()
                
                frame = self.draw_debug_overlay(frame, projected_gaze, screen_pos, debug_info, landmarks)
                cv2.imshow("Precise Eye Controller", frame)
                
                key = cv2.waitKey(1)
                if key == ord('q'): break
                if key == ord(' '): self.paused = not self.paused; print("Paused toggle")

        except KeyboardInterrupt: pass
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.keyboard_listener.stop()

if __name__ == "__main__":
    PreciseEyeController().run()