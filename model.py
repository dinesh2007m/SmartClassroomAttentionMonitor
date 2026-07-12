"""
Smart Classroom Attention Monitor - Phase 2 & 3: Webcam & Face Detection
Monitors student presence using a webcam feed and MediaPipe Face Detection.
"""

import os
import sys
import time

# Robust dependency checks with error flags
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


class AttentionMonitor:
    """
    Main class for the Smart Classroom Attention Monitor.
    Handles webcam capture, face detection, HUD rendering, and resource lifecycle.
    """
    def __init__(self, camera_id=0, min_detection_confidence=0.5):
        self.camera_id = camera_id
        self.window_name = "Smart Classroom Attention Monitor"
        
        # Color Palette (BGR)
        self.color_success = (100, 240, 100)  # Vibrant Green for Face Detected
        self.color_alert = (80, 80, 240)      # Vibrant Red for No Face Detected
        self.color_bracket = (255, 255, 0)     # Vibrant Cyan/Teal for brackets
        self.color_box_bg = (50, 50, 50)       # Dark Gray for thin box
        self.color_text_bg = (30, 30, 30)      # Label background
        self.color_white = (255, 255, 255)
        
        # FPS Calculation variables
        self.prev_time = 0
        self.fps = 0.0
        
        # Initialize MediaPipe Face Detection once during startup
        print("[INFO] Initializing MediaPipe Face Detection...")
        self.mp_face_detection = mp.solutions.face_detection
        self.face_detector = self.mp_face_detection.FaceDetection(
            model_selection=0,  # 0 for short-range (within 2 meters), 1 for long-range
            min_detection_confidence=min_detection_confidence
        )
        self.cap = None

    def initialize_camera(self):
        """
        Attempts to open the default webcam.
        Returns:
            bool: True if webcam initialized successfully, False otherwise.
        """
        print(f"[INFO] Connecting to camera (ID: {self.camera_id})...")
        self.cap = cv2.VideoCapture(self.camera_id)
        
        if not self.cap.isOpened():
            print("[ERROR] Camera initialization failed.", file=sys.stderr)
            return False
            
        print("[INFO] Camera started successfully.")
        return True

    def process_frame(self, frame):
        """
        Processes a BGR frame and runs face detection.
        Args:
            frame: Raw BGR frame from OpenCV.
        Returns:
            list: List of detections (if any).
        """
        # Convert BGR image to RGB for MediaPipe processing
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_detector.process(rgb_frame)
        return results.detections if results.detections else []

    def draw_hud(self, frame, face_detected, fps):
        """
        Draws a semi-transparent HUD overlay banner containing the FPS and status.
        """
        h, w, _ = frame.shape
        hud_height = 50
        
        # Create a copy for the semi-transparent black top bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, hud_height), (15, 15, 15), -1)
        
        # Blend the overlay back into the original frame (60% HUD, 40% original frame)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Draw status text (Right-aligned)
        status_text = "FACE DETECTED" if face_detected else "NO FACE DETECTED"
        status_color = self.color_success if face_detected else self.color_alert
        
        # Calculate text width to keep it properly right-aligned
        text_size = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        text_x = w - text_size[0] - 20
        text_y = 31
        
        # Draw Status
        cv2.putText(frame, status_text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2, cv2.LINE_AA)
        
        # Draw FPS (Left-aligned)
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(frame, fps_text, (20, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.color_white, 2, cv2.LINE_AA)

    def draw_face_annotations(self, frame, detections):
        """
        Draws high-tech bounding boxes and confidence scores around detected faces.
        """
        h, w, _ = frame.shape
        
        for detection in detections:
            # Extract relative bounding box
            bbox = detection.location_data.relative_bounding_box
            xmin = int(bbox.xmin * w)
            ymin = int(bbox.ymin * h)
            width = int(bbox.width * w)
            height = int(bbox.height * h)
            
            # Constrain coordinates to frame boundaries
            xmin = max(0, xmin)
            ymin = max(0, ymin)
            width = min(width, w - xmin)
            height = min(height, h - ymin)
            
            # Get confidence score
            confidence = detection.score[0] if detection.score else 0.0
            
            # 1. Draw subtle gray bounding box
            cv2.rectangle(frame, (xmin, ymin), (xmin + width, ymin + height), self.color_box_bg, 1)
            
            # 2. Draw thick cyan corner brackets
            bracket_len = max(10, int(width * 0.15))
            bracket_thickness = 3
            
            # Top-left corner
            cv2.line(frame, (xmin, ymin), (xmin + bracket_len, ymin), self.color_bracket, bracket_thickness)
            cv2.line(frame, (xmin, ymin), (xmin, ymin + bracket_len), self.color_bracket, bracket_thickness)
            
            # Top-right corner
            cv2.line(frame, (xmin + width, ymin), (xmin + width - bracket_len, ymin), self.color_bracket, bracket_thickness)
            cv2.line(frame, (xmin + width, ymin), (xmin + width, ymin + bracket_len), self.color_bracket, bracket_thickness)
            
            # Bottom-left corner
            cv2.line(frame, (xmin, ymin + height), (xmin + bracket_len, ymin + height), self.color_bracket, bracket_thickness)
            cv2.line(frame, (xmin, ymin + height), (xmin, ymin + height - bracket_len), self.color_bracket, bracket_thickness)
            
            # Bottom-right corner
            cv2.line(frame, (xmin + width, ymin + height), (xmin + width - bracket_len, ymin + height), self.color_bracket, bracket_thickness)
            cv2.line(frame, (xmin + width, ymin + height), (xmin + width, ymin + height - bracket_len), self.color_bracket, bracket_thickness)
            
            # 3. Draw confidence label pill above the top-left corner
            conf_text = f"Face: {confidence:.2f}"
            label_size = cv2.getTextSize(conf_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
            
            # Make sure label doesn't render off-screen at the top
            label_y = max(ymin - 6, label_size[1] + 6)
            
            # Draw label background rectangle
            cv2.rectangle(
                frame, 
                (xmin, label_y - label_size[1] - 4), 
                (xmin + label_size[0] + 8, label_y + 2), 
                self.color_text_bg, 
                -1
            )
            
            # Draw label text
            cv2.putText(
                frame, 
                conf_text, 
                (xmin + 4, label_y - 2), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.4, 
                self.color_white, 
                1, 
                cv2.LINE_AA
            )

    def run(self):
        """
        Main execution loop. Reads from the webcam, runs face detection, renders HUD,
        and displays the window.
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

                # Calculate smooth FPS
                curr_time = time.time()
                dt = curr_time - self.prev_time
                self.prev_time = curr_time
                if dt > 0:
                    current_fps = 1.0 / dt
                    # Smooth FPS using exponential moving average (10% current, 90% previous)
                    self.fps = (self.fps * 0.9) + (current_fps * 0.1) if self.fps > 0 else current_fps

                # Process the frame for faces
                detections = self.process_frame(frame)
                face_detected = len(detections) > 0
                
                # Annotate faces if detected
                if face_detected:
                    self.draw_face_annotations(frame, detections)
                
                # Draw high-level HUD banner
                self.draw_hud(frame, face_detected, self.fps)
                
                # Display the result frame
                cv2.imshow(self.window_name, frame)
                
                # Handle keystrokes (Exit on 'q' or 'ESC')
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break
                    
        finally:
            self.cleanup()

    def cleanup(self):
        """
        Safely releases camera and destroys windows on exit.
        """
        if self.cap is not None:
            self.cap.release()
            print("[INFO] Camera closed successfully.")
            
        cv2.destroyAllWindows()


if __name__ == "__main__":
    monitor = AttentionMonitor()
    monitor.run()
