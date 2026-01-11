import numpy as np
import cv2
import time
import math

class KalmanFilter:
    """
    Simple Kalman Filter for 2D point tracking (x, y).
    """
    def __init__(self, process_noise=1e-4, measurement_noise=1e-1, error_covariance=0.1):
        self.kf = cv2.KalmanFilter(4, 2)  # 4 state variables (x, y, dx, dy), 2 measurement vars (x, y)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0],
                                              [0, 1, 0, 0]], np.float32)
        self.kf.transitionMatrix = np.array([[1, 0, 1, 0],
                                             [0, 1, 0, 1],
                                             [0, 0, 1, 0],
                                             [0, 0, 0, 1]], np.float32)
        
        # Process Noise Covariance Matrix Q
        self.kf.processNoiseCov = np.array([[1, 0, 0, 0],
                                            [0, 1, 0, 0],
                                            [0, 0, 1, 0],
                                            [0, 0, 0, 1]], np.float32) * process_noise
                                            
        # Measurement Noise Covariance Matrix R
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * measurement_noise
        
        # Error Covariance Matrix P
        self.kf.errorCovPost = np.eye(4, dtype=np.float32) * error_covariance

    def update(self, measurement):
        """Update the filter with a new measurement (x, y)."""
        measured = np.array([[np.float32(measurement[0])], [np.float32(measurement[1])]])
        
        if not hasattr(self, 'initialized'):
            # Initialize state with first measurement
            self.kf.statePost = np.array([[measured[0,0]], [measured[1,0]], [0], [0]], dtype=np.float32)
            self.kf.statePre = self.kf.statePost.copy()
            self.initialized = True
            
        self.kf.predict()
        corrected = self.kf.correct(measured)
        return float(corrected[0]), float(corrected[1])


class DwellClicker:
    """
    Triggers a click if gaze stays within a radius for a specific time.
    """
    def __init__(self, radius=20, dwell_time=0.6):
        self.radius = radius
        self.dwell_time = dwell_time
        self.start_time = None
        self.anchor_pos = None
        
    def update(self, current_pos):
        """
        Update dwell state. Returns True if click should trigger.
        current_pos: (x, y) tuple in pixels
        """
        if current_pos is None:
            self.reset()
            return False
            
        if self.anchor_pos is None:
            self.anchor_pos = current_pos
            self.start_time = time.time()
            return False
            
        # specific distance check
        dist = math.sqrt((current_pos[0] - self.anchor_pos[0])**2 + 
                         (current_pos[1] - self.anchor_pos[1])**2)
                         
        if dist > self.radius:
            # Moved outside radius, reset
            self.anchor_pos = current_pos
            self.start_time = time.time()
            return False
        
        # Still inside radius
        elapsed = time.time() - self.start_time
        if elapsed >= self.dwell_time:
            self.reset()
            return True
            
        return False

    def reset(self):
        self.start_time = None
        self.anchor_pos = None


# 3D Geometry Helpers

def get_3d_face_model():
    """
    Returns the standard 3D coordinates of face landmarks.
    """
    model_points = np.array([
        (0.0, 0.0, 0.0),             # Nose tip
        (0.0, -330.0, -65.0),        # Chin
        (-225.0, 170.0, -135.0),     # Left eye left corner
        (225.0, 170.0, -135.0),      # Right eye right corner
        (-150.0, -150.0, -125.0),    # Left Mouth corner
        (150.0, -150.0, -125.0)      # Right Mouth corner
    ], dtype=np.float64)
    return model_points

def get_face_box_points():
    """
    Returns 3D coordinates for a bounding box around the face model.
    Adjusted to fit standard face measurments better.
    """
    # Box dimensions (mm approx)
    x_w = 150 # Total width 300
    y_h = 200 # Total height 400
    z_d = 150 # Total depth 300 (roughly center of head to back)
    
    # Center approx at (0, -50, -50) relative to nose tip
    points = np.float32([
        [-x_w, -y_h, -z_d],
        [-x_w, y_h, -z_d],
        [x_w, y_h, -z_d],
        [x_w, -y_h, -z_d],
        [-x_w, -y_h, z_d],
        [-x_w, y_h, z_d],
        [x_w, y_h, z_d],
        [x_w, -y_h, z_d],
    ])
    return points

def estimate_head_pose(landmarks, img_w, img_h):
    """
    SolvePnP to estimate head rotation and translation.
    """
    # 2D image points from MediaPipe
    # Indices must match get_3d_face_model
    # 1: Nose tip, 152: Chin, 33: Left Eye Corn, 263: Right Eye Corn, 61: L Mouth, 291: R Mouth
    avg_face_indices = [1, 152, 33, 263, 61, 291]
    
    image_points = []
    for idx in avg_face_indices:
        lm = landmarks.landmark[idx]
        image_points.append((lm.x * img_w, lm.y * img_h))
        
    image_points = np.array(image_points, dtype=np.float64)
    model_points = get_3d_face_model()
    
    # Camera internals approximation
    focal_length = img_w
    center = (img_w / 2, img_h / 2)
    camera_matrix = np.array(
        [[focal_length, 0, center[0]],
         [0, focal_length, center[1]],
         [0, 0, 1]], dtype=np.float64
    )
    
    dist_coeffs = np.zeros((4,1)) # Assuming no lens distortion
    
    success, rotation_vector, translation_vector = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )
    
    return success, rotation_vector, translation_vector, camera_matrix, dist_coeffs

def calculate_3d_gaze_vector(landmarks, rotation_vector, translation_vector, camera_matrix, dist_coeffs):
    """
    Calculate 3D gaze rays using iris landmarks.
    """
    def get_point(idx):
        lm = landmarks.landmark[idx]
        return np.array([lm.x, lm.y, lm.z]) 

    # Left Eye
    l_eye_center = (get_point(33) + get_point(133)) / 2
    l_iris_center = get_point(468) # 468 is center of Left Iris
    l_gaze_vec = l_iris_center - l_eye_center
    
    # Right Eye
    r_eye_center = (get_point(362) + get_point(263)) / 2
    r_iris_center = get_point(473) # 473 is center of Right Iris
    r_gaze_vec = r_iris_center - r_eye_center
    
    # Average vector
    avg_gaze_vec = (l_gaze_vec + r_gaze_vec) / 2
    
    # Normalize
    norm = np.linalg.norm(avg_gaze_vec)
    if norm == 0:
        return np.array([0, 0, 1])
    
    return avg_gaze_vec / norm

def project_ray_to_screen(gaze_vector, landmarks, center_gaze_vector=None):
    """
    Convert 3D gaze vector to Pitch and Yaw angles.
    This is much more stable than planar projection (slope) which explodes at 90 deg.
    Returns: (yaw, pitch) in radians
    """
    dx = gaze_vector[0]
    dy = gaze_vector[1]
    dz = gaze_vector[2]
    
    # Yaw: Horizontal angle (around Y axis)
    # Pitch: Vertical angle (around X axis)
    # Note: gaze_vector is normalized.
    
    yaw = math.atan2(dx, -dz) # -dz because camera looks down -Z? 
                             # Let's assume standard camera frame: X right, Y down, Z forward (into scene).
                             # If Z is forward, then atan2(dx, dz).
                             # But in MediaPipe/CV, Z often points OUT or is scaling.
                             # Let's use simple atan2(dx, dz) and let calibration handle the sign/offset.
    
    pitch = math.asin(np.clip(dy, -1.0, 1.0))
    
    return yaw, pitch
