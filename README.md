# Smart Classroom Attention Monitor

A Computer Vision application for HackZen 2026 that monitors student attention during online or offline classes using a webcam feed.

## Fixed Tech Stack
- Python 3
- OpenCV
- MediaPipe Face Mesh
- NumPy

## Final Detection States
1. **Attentive**: Looking at screen or camera.
2. **Distracted**: Looking away for more than 2 seconds.
3. **Drowsy**: Eyes closed continuously for more than 2 seconds.
4. **No Face Detected**: No face visible in the frame.

## Project Structure
```
SmartClassroomAttentionMonitor/
│
├── model.py            # Main entry point and environment verification script
├── requirements.txt    # Project dependencies
├── outputs/            # Directory for storing run outputs (logs/data)
├── screenshots/        # Directory for capturing system screenshots
├── videos/             # Directory for output demonstration videos
└── README.md           # This documentation file
```

## Getting Started

### 1. Set Up Virtual Environment
Create and activate a virtual environment inside this project folder:
```bash
python -m venv .venv
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
# On Windows (CMD):
.venv\Scripts\activate.bat
# On macOS/Linux:
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Verify Setup
Run the `model.py` script to verify that all dependencies are installed and accessible:
```bash
python model.py
```
