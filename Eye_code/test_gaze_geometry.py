import unittest
import numpy as np
import time
import cv2
from gaze_core import KalmanFilter, DwellClicker, get_3d_face_model, estimate_head_pose, calculate_3d_gaze_vector, project_ray_to_screen

# Mock classes for MediaPipe structures
class MockLandmark:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

class MockLandmarks:
    def __init__(self, count=478):
        # Generate generic face-like landmarks
        # We need specific indices for PnP: [1, 152, 33, 263, 61, 291]
        self.landmark = [MockLandmark(0.5, 0.5, 0.0)] * count
        
        # Set specific keypoints to form a "Face" 
        # (Very rough approx just to pass PnP without singular matrix)
        self.landmark[1] = MockLandmark(0.5, 0.5, -0.05)   # Nose
        self.landmark[152] = MockLandmark(0.5, 0.8, -0.05) # Chin
        self.landmark[33] = MockLandmark(0.4, 0.4, -0.05)  # Left Eye Corn
        self.landmark[263] = MockLandmark(0.6, 0.4, -0.05) # Right Eye Corn
        self.landmark[61] = MockLandmark(0.45, 0.7, -0.05) # L Mouth
        self.landmark[291] = MockLandmark(0.55, 0.7, -0.05) # R Mouth
        
        # Irises (for gaze vector)
        self.landmark[468] = MockLandmark(0.42, 0.42, -0.05) # L Iris
        self.landmark[473] = MockLandmark(0.58, 0.42, -0.05) # R Iris

class TestGazeSystem(unittest.TestCase):
    
    def test_kalman_filter(self):
        print("Testing Kalman Filter...")
        kf = KalmanFilter(process_noise=1e-5, measurement_noise=0.1)
        
        # Test 1: Static point convergence
        measurements = [10.0] * 50
        filtered = []
        for z in measurements:
            filtered.append(kf.update((z, z))[0])
            
        print(f"  Final filtered value: {filtered[-1]:.4f} (Expected ~10.0)")
        self.assertAlmostEqual(filtered[-1], 10.0, delta=0.5)
        
        # Test 2: Noise reduction
        noisy_measurements = [10.0 + ((-1)**i * 2.0) for i in range(10)] # 8.0, 12.0 ...
        filtered_noisy = []
        for z in noisy_measurements:
            filtered_noisy.append(kf.update((z, z))[0])
            
        variance_input = np.var(noisy_measurements)
        variance_output = np.var(filtered_noisy)
        print(f"  Input Variance: {variance_input:.4f}, Output Variance: {variance_output:.4f}")
        self.assertLess(variance_output, variance_input, "Kalman filter should reduce variance")

    def test_dwell_clicker(self):
        print("Testing Dwell Clicker...")
        clicker = DwellClicker(radius=10, dwell_time=0.1)
        
        # Scenario 1: Moving around (no click)
        self.assertFalse(clicker.update((0,0)))
        time.sleep(0.05)
        self.assertFalse(clicker.update((50,50))) # Moved far
        time.sleep(0.08)
        self.assertFalse(clicker.update((50,50))) # Stayed but timer reset on prev move
        
        # Scenario 2: Dwell (click)
        clicker.reset()
        self.assertFalse(clicker.update((100,100))) # Start dwell
        time.sleep(0.12) # Wait > dwell_time
        triggered = clicker.update((102,102)) # Small move within radius
        print(f"  Dwell Triggered: {triggered}")
        self.assertTrue(triggered)
        
        # Check reset
        self.assertFalse(clicker.update((102,102))) # Should be reset

    def test_geometry_math(self):
        print("Testing Geometry Math...")
        landmarks = MockLandmarks()
        w, h = 640, 480
        
        # 1. Head Pose
        success, rot, trans, cam, dist = estimate_head_pose(landmarks, w, h)
        print(f"  SolvePnP Success: {success}")
        self.assertTrue(success)
        self.assertIsNotNone(rot)
        self.assertIsNotNone(trans)
        
        # 2. Gaze Vector
        gaze = calculate_3d_gaze_vector(landmarks, rot, trans, cam, dist)
        print(f"  Gaze Vector: {gaze}")
        # Norm should be 1
        self.assertAlmostEqual(np.linalg.norm(gaze), 1.0, delta=0.01)
        
        # 3. Projection
        proj = project_ray_to_screen(gaze, landmarks)
        print(f"  Projected Point: {proj}")
        self.assertIsNotNone(proj[0])
        self.assertIsNotNone(proj[1])

if __name__ == '__main__':
    unittest.main()
