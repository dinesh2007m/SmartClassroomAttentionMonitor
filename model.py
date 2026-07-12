"""
Smart Classroom Attention Monitor - Phases 4, 5 & 6
Monitors student attention and drowsiness using MediaPipe Face Mesh,
estimating head orientation and Eye Aspect Ratio (EAR) in real-time.
"""

import os
import sys
import time

# Dependency verification flags
dependency_error = False

try:
    import cv2
except ImportError as e:
    print("[ERROR] OpenCV (opencv-python) is NOT installed.", file=sys.stderr)
    print(f"Detail: {e}", file=sys.stderr)
    dependency_error = True

try:
    import numpy as np
except ImportError as e:
    print("[ERROR] NumPy is NOT installed.", file=sys.stderr)
    print(f"Detail: {e}", file=sys.stderr)
    dependency_error = True

try:
    import mediapipe as mp
except ImportError as e:
    print("[ERROR] MediaPipe is NOT installed.", file=sys.stderr)
    print(f"Detail: {e}", file=sys.stderr)
    dependency_error = True

if dependency_error:
    print("[ERROR] Cannot run Attention Monitor due to missing dependencies.", file=sys.stderr)
    sys.exit(1)


class FaceState:
    """
    Maintains the temporal state and historical metric variables for a tracked face.
    """
    def __init__(self):
        self.last_seen = time.time()
        self.ear_history = []
        
        # State tracking timers
        self.drowsy_start_time = None
        self.distracted_start_time = None
        
        # Output status states
        self.is_drowsy = False
        self.is_distracted = False
        self.direction = "FORWARD"
        self.drowsy_duration = 0.0
        self.distracted_duration = 0.0
        self.ear = 0.0


class AttentionMonitor:
    """
    Main class for the Smart Classroom Attention Monitor.
    Integrates webcam, MediaPipe Face Mesh, Head Orientation, and Drowsiness tracking.
    """
    def __init__(self, camera_id=0, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        self.camera_id = camera_id
        self.window_name = "Smart Classroom Attention Monitor"
        
        # BGR Color Palette
        self.color_success = (100, 240, 100)    # Vibrant Green (ATTENTIVE)
        self.color_alert = (80, 80, 240)        # Vibrant Red (DROWSY / NO FACE)
        self.color_warning = (80, 200, 240)     # Vibrant Amber/Yellow (DISTRACTED)
        self.color_bracket = (255, 255, 0)      # Vibrant Cyan for corner brackets
        self.color_mesh = (200, 200, 200)       # Light gray for general mesh dots
        self.color_eye = (255, 255, 0)          # Cyan for eye contour connections
        self.color_mouth = (0, 165, 255)        # Orange for mouth contour
        self.color_nose = (255, 100, 180)       # Pink for nose outline
        self.color_box_bg = (50, 50, 50)        # Dark Gray for thin box
        self.color_text_bg = (30, 30, 30)       # Label background
        self.color_white = (255, 255, 255)
        
        # FPS calculation variables
        self.prev_time = 0
        self.fps = 0.0
        
        # EAR Threshold
        self.ear_threshold = 0.20
        
        # Head Pose Ratio Thresholds (Cheek-to-Nose Yaw, Forehead-to-Chin Pitch)
        self.yaw_left_threshold = 1.45
        self.yaw_right_threshold = 0.65
        self.pitch_down_threshold = 1.55
        
        # Tracked face states (keys: tracker index/id)
        self.tracked_faces = {}
        self.next_face_id = 0
        
        # Initialize MediaPipe Face Mesh once during startup
        print("[INFO] Initializing MediaPipe Face Mesh...")
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=4,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        self.cap = None
        
        # Define Mesh connection loops for custom visualization
        self.right_eye_indices = [33, 160, 158, 133, 153, 144]
        self.left_eye_indices = [362, 385, 386, 263, 374, 380]
        self.mouth_indices = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
        self.nose_indices = [168, 6, 197, 195, 5, 4, 1, 19, 94]
        self.outline_indices = [
            10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
            152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
        ]

    def initialize_camera(self):
        """
        Attempts to open the default webcam.
        """
        print(f"[INFO] Connecting to camera (ID: {self.camera_id})...")
        self.cap = cv2.VideoCapture(self.camera_id)
        
        if not self.cap.isOpened():
            print("[ERROR] Camera initialization failed.", file=sys.stderr)
            return False
            
        print("[INFO] Camera started successfully.")
        return True

    def calculate_ear(self, landmarks, eye_indices):
        """
        Calculates Eye Aspect Ratio (EAR) for a single eye.
        """
        # Get coordinates for the 6 landmark points
        pts = [landmarks[idx] for idx in eye_indices]
        
        # Verticals
        d_v1 = np.linalg.norm(pts[1] - pts[5])
        d_v2 = np.linalg.norm(pts[2] - pts[4])
        
        # Horizontal
        d_h = np.linalg.norm(pts[0] - pts[3])
        
        # Compute EAR
        ear = (d_v1 + d_v2) / (2.0 * d_h + 1e-6)
        return ear

    def process_head_pose(self, landmarks):
        """
        Estimates head direction based on relative facial landmark ratios.
        Returns:
            str: Direction ('LEFT', 'RIGHT', 'DOWN', 'FORWARD')
            float: Yaw ratio
            float: Pitch ratio
        """
        # Landmark indices: Nose tip (1), Right Cheek (234), Left Cheek (454), Forehead (10), Chin (152)
        p_nose = landmarks[1]
        p_right_cheek = landmarks[234]
        p_left_cheek = landmarks[454]
        p_forehead = landmarks[10]
        p_chin = landmarks[152]
        
        # Compute horizontal distance ratio (Cheek-to-Nose)
        dist_left = np.linalg.norm(p_nose - p_left_cheek)
        dist_right = np.linalg.norm(p_nose - p_right_cheek)
        yaw_ratio = dist_left / (dist_right + 1e-6)
        
        # Compute vertical distance ratio (Forehead-to-Chin)
        dist_forehead = np.linalg.norm(p_nose - p_forehead)
        dist_chin = np.linalg.norm(p_nose - p_chin)
        pitch_ratio = dist_forehead / (dist_chin + 1e-6)
        
        # Classify head direction
        if yaw_ratio > self.yaw_left_threshold:
            direction = "LEFT"
        elif yaw_ratio < self.yaw_right_threshold:
            direction = "RIGHT"
        elif pitch_ratio > self.pitch_down_threshold:
            direction = "DOWN"
        else:
            direction = "FORWARD"
            
        return direction, yaw_ratio, pitch_ratio

    def update_tracked_faces(self, new_landmarks_list):
        """
        Associates incoming face landmarks to existing face tracks using simple distance matching,
        updates temporal states, and removes dead tracks.
        """
        current_time = time.time()
        updated_tracks = {}
        
        # Keep track of which new detections are matched
        matched_detections = set()
        
        # 1. Match new detections to existing tracks
        for face_id, state in self.tracked_faces.items():
            # Use the nose tip from the last seen position
            best_idx = -1
            min_dist = float('inf')
            
            for idx, landmarks in enumerate(new_landmarks_list):
                if idx in matched_detections:
                    continue
                
                # Distance between nose tips (index 1)
                dist = np.linalg.norm(state.last_nose_pt - landmarks[1])
                
                if dist < min_dist:
                    min_dist = dist
                    best_idx = idx
            
            # Threshold distance for match (15% of screen width)
            if best_idx != -1 and min_dist < 0.15:
                matched_detections.add(best_idx)
                landmarks = new_landmarks_list[best_idx]
                
                # Update tracking details
                state.last_seen = current_time
                state.last_nose_pt = landmarks[1]
                
                # Calculate EAR and smooth
                left_ear = self.calculate_ear(landmarks, self.left_eye_indices)
                right_ear = self.calculate_ear(landmarks, self.right_eye_indices)
                ear = (left_ear + right_ear) / 2.0
                
                state.ear_history.append(ear)
                if len(state.ear_history) > 5:
                    state.ear_history.pop(0)
                state.ear = np.mean(state.ear_history)
                
                # Drowsiness temporal logic (Phase 6)
                if state.ear < self.ear_threshold:
                    if state.drowsy_start_time is None:
                        state.drowsy_start_time = current_time
                    state.drowsy_duration = current_time - state.drowsy_start_time
                    if state.drowsy_duration >= 2.0:
                        state.is_drowsy = True
                else:
                    state.drowsy_start_time = None
                    state.drowsy_duration = 0.0
                    state.is_drowsy = False
                
                # Head Orientation / Direction logic (Phase 5)
                direction, yaw_ratio, pitch_ratio = self.process_head_pose(landmarks)
                state.direction = direction
                
                if direction != "FORWARD":
                    if state.distracted_start_time is None:
                        state.distracted_start_time = current_time
                    state.distracted_duration = current_time - state.distracted_start_time
                    if state.distracted_duration >= 2.0:
                        state.is_distracted = True
                else:
                    state.distracted_start_time = None
                    state.distracted_duration = 0.0
                    state.is_distracted = False
                
                updated_tracks[face_id] = state
                
        # 2. Spawn new tracks for unmatched detections
        for idx, landmarks in enumerate(new_landmarks_list):
            if idx in matched_detections:
                continue
                
            new_state = FaceState()
            new_state.last_seen = current_time
            new_state.last_nose_pt = landmarks[1]
            
            # Initial EAR
            left_ear = self.calculate_ear(landmarks, self.left_eye_indices)
            right_ear = self.calculate_ear(landmarks, self.right_eye_indices)
            new_state.ear = (left_ear + right_ear) / 2.0
            new_state.ear_history.append(new_state.ear)
            
            # Initial Orientation
            direction, _, _ = self.process_head_pose(landmarks)
            new_state.direction = direction
            
            updated_tracks[self.next_face_id] = new_state
            self.next_face_id += 1
            
        # 3. Filter out stale tracks (inactive for more than 1 second)
        active_tracks = {}
        for face_id, state in updated_tracks.items():
            if current_time - state.last_seen <= 1.0:
                active_tracks[face_id] = state
                
        self.tracked_faces = active_tracks

    def draw_hud(self, frame, num_faces, primary_state, fps):
        """
        Draws the comprehensive HUD banner at the top of the video feed.
        """
        h, w, _ = frame.shape
        hud_height = 65
        
        # Semi-transparent HUD background banner
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, hud_height), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Status Resolution (Priority: NO FACE > DROWSY > DISTRACTED > ATTENTIVE)
        if num_faces == 0:
            status_text = "NO FACE DETECTED"
            status_color = self.color_alert
        elif primary_state.is_drowsy:
            status_text = "DROWSY"
            status_color = self.color_alert
        elif primary_state.is_distracted:
            status_text = "DISTRACTED"
            status_color = self.color_warning
        else:
            status_text = "ATTENTIVE"
            status_color = self.color_success
            
        # Draw Column 1: FPS and Face Count
        fps_text = f"FPS: {fps:.1f}"
        faces_text = f"Faces: {num_faces}"
        cv2.putText(frame, fps_text, (20, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.color_white, 1, cv2.LINE_AA)
        cv2.putText(frame, faces_text, (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.color_white, 1, cv2.LINE_AA)
        
        # Draw Columns 2 & 3: Details of primary face
        if num_faces > 0 and primary_state is not None:
            dir_text = f"Direction: {primary_state.direction}"
            ear_text = f"EAR: {primary_state.ear:.2f}"
            
            # Show timers depending on which is counting
            if primary_state.drowsy_duration > 0:
                timer_text = f"Closed Eyes: {primary_state.drowsy_duration:.1f}s"
            elif primary_state.distracted_duration > 0:
                timer_text = f"Distracted: {primary_state.distracted_duration:.1f}s"
            else:
                timer_text = "Timer: 0.0s"
                
            # Compute dynamic X coordinates based on frame width
            col2_x = int(w * 0.25)
            col3_x = int(w * 0.55)
            
            cv2.putText(frame, dir_text, (col2_x, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.color_white, 1, cv2.LINE_AA)
            cv2.putText(frame, ear_text, (col2_x, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.color_white, 1, cv2.LINE_AA)
            cv2.putText(frame, timer_text, (col3_x, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.color_white, 1, cv2.LINE_AA)
            
        # Draw large status label right-aligned
        text_size = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        text_x = w - text_size[0] - 20
        text_y = 39
        cv2.putText(frame, status_text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2, cv2.LINE_AA)

    def draw_face_wireframe(self, frame, landmarks):
        """
        Draws facial outlines and connectors (eyes, nose, mouth, face contour)
        for a high-tech mesh visualization.
        """
        h, w, _ = frame.shape
        
        # Helper to convert normalized coordinate points to pixel pairs
        def to_pixels(pt):
            return int(pt[0] * w), int(pt[1] * h)
            
        # Draw Outlines
        def draw_loop(indices, color, thickness=1):
            pts = [to_pixels(landmarks[idx]) for idx in indices]
            for i in range(len(pts)):
                cv2.line(frame, pts[i], pts[(i + 1) % len(pts)], color, thickness, cv2.LINE_AA)
                
        def draw_line(indices, color, thickness=1):
            pts = [to_pixels(landmarks[idx]) for idx in indices]
            for i in range(len(pts) - 1):
                cv2.line(frame, pts[i], pts[i + 1], color, thickness, cv2.LINE_AA)
                
        # Draw specific facial feature connectors
        draw_loop(self.left_eye_indices, self.color_eye, 1)
        draw_loop(self.right_eye_indices, self.color_eye, 1)
        draw_loop(self.mouth_indices, self.color_mouth, 1)
        draw_line(self.nose_indices, self.color_nose, 1)
        draw_loop(self.outline_indices, self.color_mesh, 1)
        
        # Draw small landmark point circles on key components
        for idx in (self.left_eye_indices + self.right_eye_indices + self.nose_indices + self.mouth_indices):
            cx, cy = to_pixels(landmarks[idx])
            cv2.circle(frame, (cx, cy), 1, self.color_bracket, -1)

    def draw_bounding_box(self, frame, landmarks, confidence):
        """
        Draws high-tech bounding boxes with target corner brackets around the face.
        """
        h, w, _ = frame.shape
        
        # Calculate bounding box coordinates based on landmark extremities
        x_coords = [pt[0] * w for pt in landmarks]
        y_coords = [pt[1] * h for pt in landmarks]
        
        xmin = int(min(x_coords))
        ymin = int(min(y_coords))
        xmax = int(max(x_coords))
        ymax = int(max(y_coords))
        
        # Add padding
        pad_x = int((xmax - xmin) * 0.08)
        pad_y = int((ymax - ymin) * 0.08)
        
        xmin = max(0, xmin - pad_x)
        ymin = max(0, ymin - pad_y)
        xmax = min(w, xmax + pad_x)
        ymax = min(h, ymax + pad_y)
        
        width = xmax - xmin
        height = ymax - ymin
        
        # 1. Thin box boundary
        cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), self.color_box_bg, 1)
        
        # 2. Corner brackets
        bracket_len = max(10, int(width * 0.15))
        bracket_thickness = 3
        
        # Top-left
        cv2.line(frame, (xmin, ymin), (xmin + bracket_len, ymin), self.color_bracket, bracket_thickness)
        cv2.line(frame, (xmin, ymin), (xmin, ymin + bracket_len), self.color_bracket, bracket_thickness)
        # Top-right
        cv2.line(frame, (xmax, ymin), (xmax - bracket_len, ymin), self.color_bracket, bracket_thickness)
        cv2.line(frame, (xmax, ymin), (xmax, ymin + bracket_len), self.color_bracket, bracket_thickness)
        # Bottom-left
        cv2.line(frame, (xmin, ymax), (xmin + bracket_len, ymax), self.color_bracket, bracket_thickness)
        cv2.line(frame, (xmin, ymax), (xmin, ymax - bracket_len), self.color_bracket, bracket_thickness)
        # Bottom-right
        cv2.line(frame, (xmax, ymax), (xmax - bracket_len, ymax), self.color_bracket, bracket_thickness)
        cv2.line(frame, (xmax, ymax), (xmax, ymax - bracket_len), self.color_bracket, bracket_thickness)
        
        # 3. Label above top-left corner
        conf_text = f"Face: {confidence:.2f}"
        label_size = cv2.getTextSize(conf_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
        label_y = max(ymin - 6, label_size[1] + 6)
        
        cv2.rectangle(frame, (xmin, label_y - label_size[1] - 4), (xmin + label_size[0] + 8, label_y + 2), self.color_text_bg, -1)
        cv2.putText(frame, conf_text, (xmin + 4, label_y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.color_white, 1, cv2.LINE_AA)

    def run(self):
        """
        Main execution loop.
        """
        if not self.initialize_camera():
            print("[ERROR] Camera could not be opened. Exiting.", file=sys.stderr)
            return

        self.prev_time = time.time()
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("[WARNING] Empty frame received from camera.", file=sys.stderr)
                    continue
                    
                # Mirror frame horizontally for a more natural mirror view
                frame = cv2.flip(frame, 1)
                h, w, _ = frame.shape

                # Calculate smooth FPS
                curr_time = time.time()
                dt = curr_time - self.prev_time
                self.prev_time = curr_time
                if dt > 0:
                    current_fps = 1.0 / dt
                    self.fps = (self.fps * 0.9) + (current_fps * 0.1) if self.fps > 0 else current_fps

                # Run Face Mesh
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.face_mesh.process(rgb_frame)
                
                new_landmarks_list = []
                
                if results.multi_face_landmarks:
                    for face_landmarks in results.multi_face_landmarks:
                        # Extract landmark positions as [x, y, z] numpy arrays
                        landmarks = np.array([[lm.x, lm.y, lm.z] for lm in face_landmarks.landmark])
                        new_landmarks_list.append(landmarks)
                        
                        # Draw high-tech wireframe mesh
                        self.draw_face_wireframe(frame, landmarks)
                        
                        # Draw target box
                        self.draw_bounding_box(frame, landmarks, 1.0)
                        
                # Update tracking lists and timers
                self.update_tracked_faces(new_landmarks_list)
                num_faces = len(self.tracked_faces)
                
                # Fetch details of the primary tracked face (index 0)
                primary_state = None
                if num_faces > 0:
                    primary_key = sorted(list(self.tracked_faces.keys()))[0]
                    primary_state = self.tracked_faces[primary_key]
                    
                # Draw top HUD
                self.draw_hud(frame, num_faces, primary_state, self.fps)
                
                # Display output
                cv2.imshow(self.window_name, frame)
                
                # Keystroke bindings (Exit on 'q' or 'ESC')
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break
                    
        finally:
            self.cleanup()

    def cleanup(self):
        """
        Gracefully releases camera and closes UI windows.
        """
        if self.cap is not None:
            self.cap.release()
            print("[INFO] Camera closed successfully.")
            
        cv2.destroyAllWindows()


if __name__ == "__main__":
    monitor = AttentionMonitor()
    monitor.run()
