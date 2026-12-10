import math
import cv2
import numpy as np
from ultralytics import YOLO
# Import the existing object to ensure compatibility with GraspingNode
from .marker_detector import MarkerDetectionResult

def _rvec_to_quat(rvec):
    """Rodrigues vector -> quaternion (x, y, z, w)."""
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    w = math.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0
    x = math.copysign(math.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2.0, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2.0, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2.0, R[1, 0] - R[0, 1])
    return x, y, z, w


class YoloPoseEstimator:
    EDGE_MARGIN_PX = 8   # detections with a keypoint closer than this to the image border are ignored
    MIN_DIST_M = 0.08    # PnP results closer than this to the camera are degenerate -> ignored
    MAX_REPROJ_PX = 3.0  # mean reprojection error above this means the 4 keypoints are inconsistent
    def __init__(self, model_path='yolov8s-pose.pt', calib_file_path='camera_calibration.npz'):
        # Load the YOLOv8 pose estimation model
        self.model = YOLO(model_path)
        
        # Define the 3D coordinates of the target object (3cm x 3cm block)
        # 3cm = 0.03m. Half of 3cm is 0.015m.
        self.object_3d_points = np.array([
            [-0.015,  0.015, 0.0], # Top-Left (Pt1)
            [ 0.015,  0.015, 0.0], # Top-Right (Pt2)
            [ 0.015, -0.015, 0.0], # Bottom-Right (Pt3)
            [-0.015, -0.015, 0.0]  # Bottom-Left (Pt4)
        ], dtype=np.float32)

        try:
            calib_data = np.load(calib_file_path)
            
            # Using standard OpenCV calibration keys ('mtx', 'dist')
            # Modify these keys if your calibration script used different ones
            self.camera_matrix = calib_data['mtx']
            self.dist_coeffs = calib_data['dist']
            print(f"[INFO] Successfully loaded calibration data from: {calib_file_path}")
            
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Camera calibration not found: {calib_file_path}. "
                "Set calib_file_path to the real .npz file containing mtx and dist."
            ) from exc

    def process_and_draw_cube_3d(self, frame):
        """
        Run pose estimation, solve PnP, draw 3D axes, and return compatible dict.
        """
        results = self.model(frame, verbose=False)
        detected_objects = {}
        target_id = 1 # Assuming a single target object for now
        drawn_image = frame.copy()
        
        if len(results) > 0 and results[0].keypoints is not None and len(results[0].keypoints.xy) > 0:
            # Extract 2D keypoints
            keypoints_2d = results[0].keypoints.xy[0].cpu().numpy()
            
            # Reject views where the cube touches the image border (e.g. right before grasping, when the
            # cube slides out of the bottom of the frame): YOLO still predicts 4 corners with high
            # confidence there, but they are guesses and PnP turns them into a wildly wrong pose.
            h, w = frame.shape[:2]
            m = self.EDGE_MARGIN_PX
            inside = bool(((keypoints_2d[:, 0] > m) & (keypoints_2d[:, 0] < w - 1 - m) &
                           (keypoints_2d[:, 1] > m) & (keypoints_2d[:, 1] < h - 1 - m)).all())
            if not inside:
                cv2.putText(drawn_image, "cube at image edge - ignored", (20, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Ensure at least 4 keypoints are available for PnP
            if len(keypoints_2d) == 4 and inside and np.isfinite(keypoints_2d).all() and (keypoints_2d > 0).all():
                # Model keypoint order is [left, right, top, bottom]; reorder to go around the face
                # (left, top, right, bottom = clockwise on screen) to match object_3d_points TL, TR, BR, BL.
                image_points = np.array(keypoints_2d[[0, 2, 1, 3]], dtype=np.float32)
                
                # Calculate SE(3) using OpenCV solvePnP
                success, rvec, tvec = cv2.solvePnP(
                    self.object_3d_points, image_points,
                    self.camera_matrix, self.dist_coeffs,
                    flags=cv2.SOLVEPNP_ITERATIVE
                )
                
                if success:
                    # Sanity checks: degenerate (too close) or inconsistent keypoints -> ignore
                    proj, _ = cv2.projectPoints(self.object_3d_points, rvec, tvec,
                                                self.camera_matrix, self.dist_coeffs)
                    reproj = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - image_points, axis=1)))
                    if np.linalg.norm(tvec) < self.MIN_DIST_M or tvec[2] <= 0 or reproj > self.MAX_REPROJ_PX:
                        cv2.putText(drawn_image, f"bad pose ignored (reproj {reproj:.1f}px)", (20, 60),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        success = False

                if success:
                    # Draw 3D coordinate axes (length: 5cm)
                    cv2.drawFrameAxes(drawn_image, self.camera_matrix, self.dist_coeffs, rvec, tvec, 0.05, 3)
                    
                    # Wrap the result into the compatibility object
                    detected_objects[target_id] = MarkerDetectionResult(corners=image_points, rvec=rvec.reshape(3), tvec=tvec.reshape(3))
                    
        return drawn_image, detected_objects
        
    def _solve_keypoints(self, keypoints_2d, frame_shape):
        """Same checks as process_and_draw_cube_3d, for one detection.
        Returns (image_points, rvec, tvec, None) or (None, None, None, reason)."""
        h, w = frame_shape[:2]
        m = self.EDGE_MARGIN_PX
        if len(keypoints_2d) != 4 or not np.isfinite(keypoints_2d).all() or not (keypoints_2d > 0).all():
            return None, None, None, 'bad keypoints'
        inside = bool(((keypoints_2d[:, 0] > m) & (keypoints_2d[:, 0] < w - 1 - m) &
                       (keypoints_2d[:, 1] > m) & (keypoints_2d[:, 1] < h - 1 - m)).all())
        if not inside:
            return None, None, None, 'edge'
        image_points = np.array(keypoints_2d[[0, 2, 1, 3]], dtype=np.float32)
        ok, rvec, tvec = cv2.solvePnP(self.object_3d_points, image_points, self.camera_matrix,
                                      self.dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None, None, None, 'pnp failed'
        proj, _ = cv2.projectPoints(self.object_3d_points, rvec, tvec, self.camera_matrix, self.dist_coeffs)
        reproj = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - image_points, axis=1)))
        if np.linalg.norm(tvec) < self.MIN_DIST_M or tvec[2] <= 0 or reproj > self.MAX_REPROJ_PX:
            return None, None, None, f'bad pose (reproj {reproj:.1f}px)'
        return image_points, rvec.reshape(3), tvec.reshape(3), None

    @staticmethod
    def _hsv_color(frame, image_points, min_sat=90, min_val=50, min_frac=0.4):
        """Dominant red/green/blue inside the keypoint quad (OpenCV hue 0-179), None if unclear.
        Red includes orange (hue <= 20): under the arena's evening light the red cube reads hue 3-12 and
        was split between "red" and "unclear -> YOLO class says green" (hardware 2026-12-08).
        The quad often covers some white desk, so the vote is among the COLOURED pixels: the winner needs
        min_frac of the quad, or a clear majority (>= 70 %) of the coloured pixels when those are >= 15 %."""
        mask = np.zeros(frame.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, image_points.astype(np.int32), 1)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[mask > 0]
        if len(hsv) < 10:
            return None
        h, sat, val = hsv[:, 0].astype(int), hsv[:, 1], hsv[:, 2]
        ok = (sat >= min_sat) & (val >= min_val)
        votes = {'red': int((ok & ((h <= 20) | (h >= 160))).sum()), 'green': int((ok & (h > 35) & (h < 95)).sum()),
                 'blue': int((ok & (h >= 95) & (h < 140)).sum())}
        best = max(votes, key=votes.get)
        n_ok = int(ok.sum())
        if votes[best] >= min_frac * len(hsv):
            return best
        if n_ok >= 0.15 * len(hsv) and votes[best] >= 0.7 * n_ok:
            return best
        return None

    def process_all_cubes(self, frame):
        """One YOLO inference -> (drawn_image, detected_objects, cubes).

        detected_objects: identical to process_and_draw_cube_3d (first detection only, key 1) so the
        legacy /yolo_detector/cube_pose stays unchanged.
        cubes: list of dicts for EVERY detection that passes the checks:
          {"color": "red|green|blue", "conf", "x", "y", "z" (camera optical frame, m, centre of the
           visible face), "u", "v" (pixel centre of the 4 keypoints)}
        """
        results = self.model(frame, verbose=False)
        detected_objects, cubes = {}, []
        drawn_image = frame.copy()
        if not (len(results) > 0 and results[0].keypoints is not None and len(results[0].keypoints.xy) > 0):
            return drawn_image, detected_objects, cubes
        r = results[0]
        kps = r.keypoints.xy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else np.zeros(len(kps), int)
        confs = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.ones(len(kps))
        n = min(len(kps), len(cls), len(confs))  # empty result can still have a (1, 0, 2) keypoint array
        for i in range(n):
            image_points, rvec, tvec, reason = self._solve_keypoints(kps[i], frame.shape)
            name = str(r.names.get(int(cls[i]), cls[i])) if hasattr(r, 'names') else str(cls[i])
            color = name.split('_')[0].lower()
            if image_points is None:
                if i == 0:
                    cv2.putText(drawn_image, f"cube 0 ignored: {reason}", (20, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                continue
            cv2.drawFrameAxes(drawn_image, self.camera_matrix, self.dist_coeffs, rvec, tvec, 0.05, 3)
            u, v = image_points.mean(axis=0)
            # The dark opening of the hole box is a black square the size of a cube top: YOLO calls it a cube
            # (hardware 2026-12-10: a "green cube" at the hole). No cube face is black.
            qm = np.zeros(frame.shape[:2], np.uint8)
            cv2.fillConvexPoly(qm, image_points.astype(np.int32), 1)
            qv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[..., 2][qm > 0]
            if len(qv) >= 10 and np.median(qv) < 40:
                continue
            yolo_color, hsv_color = color, self._hsv_color(frame, image_points)
            if hsv_color is not None and hsv_color != color:
                color = hsv_color  # YOLO class is unreliable for colour (e.g. blue seen as Red_Cube)
            cv2.putText(drawn_image, f"{color} {confs[i]:.2f}", (int(u) + 8, int(v) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            if i == 0:
                detected_objects[1] = MarkerDetectionResult(corners=image_points, rvec=rvec, tvec=tvec)
            cubes.append({'color': color, 'conf': round(float(confs[i]), 3),
                          'x': round(float(tvec[0]), 4), 'y': round(float(tvec[1]), 4),
                          'z': round(float(tvec[2]), 4), 'u': round(float(u), 1), 'v': round(float(v), 1),
                          'yolo_color': yolo_color,
                          # cube orientation (camera optical frame, x y z w): skills align the gripper with it
                          'quat': [round(float(c), 5) for c in _rvec_to_quat(rvec)]})
        return drawn_image, detected_objects, cubes

    def process_and_draw_cube_2d(self, frame):
        """
        Detects custom cube keypoints (4 points) and draws them explicitly for verification.
        Maintains return type compatibility with the existing ROS 2 node structure.
        """
        # Run YOLO inference without verbose logging
        results = self.model(frame, verbose=False)
        
        # Empty dictionary to maintain compatibility with the original unpacking logic
        detected_objects = {}
        drawn_image = frame.copy()
        
        # Check if any object is detected in the frame
        if len(results) > 0 and results[0].keypoints is not None and len(results[0].keypoints.xy) > 0:
            # Draw bounding boxes and hide default YOLO keypoints and lines
            drawn_image = results[0].plot(boxes=True, kpt_radius=0, kpt_line=False)
            
            # Extract the raw 2D coordinates of the keypoints
            keypoints_2d = results[0].keypoints.xy[0].cpu().numpy()
            
            # Colors for 4 keypoints (BGR format: Red, Green, Blue, Yellow)
            # Differentiating colors helps verify the correct order of point detection
            colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)]
            
            # Ensure at least 4 keypoints are available
            if len(keypoints_2d) == 4 and np.isfinite(keypoints_2d).all() and (keypoints_2d > 0).all():
                for i in range(4):
                    x, y = int(keypoints_2d[i][0]), int(keypoints_2d[i][1])
                    
                    # Ensure the point is actually detected (not 0,0)
                    if x > 0 and y > 0:
                        # Draw a solid circle at the keypoint
                        cv2.circle(drawn_image, (x, y), 5, colors[i], -1)
                        
                        # Add text label (Pt1, Pt2, Pt3, Pt4) to verify ordering
                        cv2.putText(drawn_image, f"Pt{i+1}", (x + 10, y - 10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[i], 2)
            
            # Display a custom text indicating cube tracker is active
            cv2.putText(drawn_image, "Cube 2D Tracker Active", (20, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                        
        return drawn_image, detected_objects
