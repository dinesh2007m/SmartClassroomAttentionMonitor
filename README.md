# 🎓 Smart Classroom Attention Monitor

### Real-Time Student Attention & Drowsiness Detection using Computer Vision

---

## 📌 Overview

**Smart Classroom Attention Monitor** is a lightweight, real-time computer vision system built for the **HackZen 2026 Open Challenge**. It detects student **attention, distraction, and drowsiness** during online classes, exams, and digital learning sessions — using nothing more than a **standard webcam**.

Unlike traditional monitoring solutions that depend on expensive hardware or cloud infrastructure, this system runs entirely **on-device, on CPU**, making it accessible, private, and easy to deploy.

---

## ❗ Problem Statement

Students attending online classes, examinations, and digital learning sessions often lose attention or become drowsy without teachers noticing immediately. Existing monitoring systems require expensive hardware or cloud infrastructure — creating a barrier for widespread adoption in classrooms and institutions with limited resources.

## 🎯 Objective

Develop a lightweight, real-time computer vision system capable of detecting student attention, distraction, and drowsiness using only a standard webcam — with no GPU and no cloud dependency.

---

## ✨ Features

| Feature | Description |
|---|---|
| 📷 Real-time Webcam Monitoring | Continuous live video analysis |
| 🙂 Face Detection | Robust detection of student's face in frame |
| 🕸️ MediaPipe Face Mesh | 468-point facial landmark tracking |
| 🧭 Head Pose Estimation | Determines gaze/head direction |
| 👀 Attention Detection | Classifies focus vs. distraction |
| 😴 Drowsiness Detection | Uses Eye Aspect Ratio (EAR) to detect closed/drooping eyes |
| ⚙️ Adaptive Calibration | Auto-calibrates to each user's baseline posture |
| 🔁 Hysteresis-based State Management | Prevents flickering/false state transitions |
| 🖥️ HUD Overlay | Live on-screen status and metrics display |
| 📸 Automatic Screenshot Capture | Captures key state-change moments |
| 🎥 Automatic Video Recording | Records monitoring sessions |
| ✅ Automated Testing Suite | Validates detection pipeline reliability |

### 🧠 System States

| State | Meaning |
|---|---|
| 🟢 `ATTENTIVE` | Student is focused and engaged |
| 🟡 `DISTRACTED` | Student's gaze/head is turned away |
| 🔴 `DROWSY` | Signs of drowsiness detected (eyes closed) |
| ⚫ `NO FACE DETECTED` | No face visible in frame |

---

## 🛠️ Tech Stack

**Language:** Python

**Libraries:**
- 🎥 OpenCV
- 🕸️ MediaPipe
- 🔢 NumPy

**Core Algorithms:**
- Eye Aspect Ratio (EAR)
- Head Pose Estimation
- Adaptive Calibration
- Temporal Hysteresis Filtering

---

## 📂 Project Structure

```
SmartClassroomAttentionMonitor/
│
├── model.py             # Main application entry point
├── requirements.txt     # Python dependencies
├── README.md            # Project documentation
├── screenshots/         # Auto-captured state screenshots
├── outputs/             # Processed output artifacts
├── videos/              # Auto-recorded session videos
└── .gitignore
```

---

## ⚙️ Installation

### 1. Clone the repository
```bash
git clone https://github.com/visvanthr/Hackzen.git
cd Hackzen
```

### 2. Create a virtual environment
```bash
python -m venv .venv
```

### 3. Activate the virtual environment

**Windows:**
```bash
.venv\Scripts\activate
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. Run the application
```bash
python model.py
```

---

## ▶️ Usage

1. Launch the application using `python model.py`.
2. Sit normally in front of the webcam during the **5-second calibration** phase.
3. Once calibrated, the system enters the **`ATTENTIVE`** state.
4. Looking away from the screen for **3 seconds** triggers **`DISTRACTED`**.
5. Closing your eyes for **2 seconds** triggers **`DROWSY`**.
6. Leaving the camera frame triggers **`NO FACE DETECTED`**.

> 💡 **Tip:** Ensure good, even lighting for the most accurate facial landmark detection.

---

## 🏗️ System Architecture

```
┌─────────────────────┐
│       Webcam         │
└──────────┬───────────┘
           ↓
┌─────────────────────┐
│ OpenCV Video Capture │
└──────────┬───────────┘
           ↓
┌───────────────────────────┐
│ MediaPipe Face Detection  │
└──────────┬─────────────────┘
           ↓
┌─────────────────────────────────┐
│ MediaPipe Face Mesh (468 Points)│
└──────────┬───────────────────────┘
           ↓
┌─────────────────────┐
│ Head Pose Estimation │
└──────────┬───────────┘
           ↓
┌─────────────────────┐
│   EAR Calculation    │
└──────────┬───────────┘
           ↓
┌─────────────────────┐
│ Adaptive Calibration │
└──────────┬───────────┘
           ↓
┌───────────────────────────────┐
│ Attention Classification Engine│
└──────────┬─────────────────────┘
           ↓
┌─────────────────────┐
│     HUD Overlay      │
└──────────┬───────────┘
           ↓
┌───────────────────────────────────┐
│ Screenshot Capture + Video Recording│
└─────────────────────────────────────┘
```

---

## 🖼️ Screenshots

![Attentive Mode](screenshots/attentive.png)
![Distracted Mode](screenshots/distracted.png)
![Drowsy Mode](screenshots/drowsy.png)
![No Face Detected](screenshots/no_face.png)

---

## 🎥 Demo Video

[▶️ Watch Demo Video Folder](https://drive.google.com/drive/folders/1dr06IjyHb-VWbYAaBWrG26lBDXh-oN0C?usp=drive_link)

[▶️ Watch Demo Video](https://drive.google.com/file/d/19fTRQpoGDrfMmGQlp5mv2VwluQvNAwfT/view?usp=drive_link)

[▶️ Watch Demo Video](https://drive.google.com/file/d/1HNjUvanXp-HiMGq2ND6CH48-g35dVXiG/view?usp=drive_link)

---

## 📊 Results

- ✅ Real-time operation achieved entirely on **CPU**
- ✅ Lightweight deployment with minimal system requirements
- ✅ **No GPU required**
- ✅ **No cloud dependency** — fully offline and privacy-preserving
- ✅ Runs seamlessly using a **standard webcam**

---

## 🚀 Future Scope

- 👥 **Multi-student monitoring** for group classroom sessions
- ☁️ **Cloud analytics dashboard** for aggregated insights
- 🗓️ **Attendance tracking** integration
- 😊 **Emotion recognition** for deeper engagement analysis
- 📱 **Mobile deployment** for on-the-go monitoring

---

## 👥 Team Details

**Team Name:** HackZen Team

| Member      | Role                      |
| ----------- | ------------------------- |
| Dinesh M    | AI / Model Engineer       |
| Sakthivel V | Documentation & GitHub    |
| Visvanth R  | Submission & Presentation |


---

## 📄 License

This project is submitted as part of **HackZen 2026 Open Challenge** and is licensed under the [MIT License](LICENSE).

---

<p align="center">Made with ❤️ for HackZen 2026 Open Challenge</p>
