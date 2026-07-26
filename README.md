# 🏏 Cricket Bowling Action Analyzer


An AI-powered computer vision and deep learning web application that analyzes cricket bowling biomechanics, measures arm/body joint kinematics in real-time, and predicts bowling action legality (detecting illegal flex/bowling "chucking").

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://cricket-action-analyzer-krkjxxgtuwsvfbiows67ni.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Pose_Estimation-orange.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-LSTM-red.svg)

---

## 📌 Features

* 🎯 **Pose Estimation & Tracking:** Tracks bowler body keypoints using **YOLOv8-Pose** and **ByteTrack** across high-speed video frames.
* 📐 **Biomechanical Angle Extraction:** Calculates real-time angles for critical bowling phases:
  * **Arm Flexion (Elbow Extension/Flexion Angle)** — Checks compliance with ICC's 15-degree elbow flex rule.
  * **Knee Brace Angle** — Measures front-knee stability at front-foot contact (FFC).
  * **Spine Tilt Angle** — Analyzes lateral trunk flexion during delivery stride.
* 🧠 **Legality Classification:** Employs a custom-trained **PyTorch LSTM neural network** to classify delivery actions as **Legal** or **Illegal**.
* 🎥 **Annotated Video Rendering:** Generates downloadable frame-by-frame annotated video clips overlaid with skeleton visuals and live metric dashboards.

---

## 🔗 Live Application

You can try the live interactive dashboard directly in your browser:  
👉 **[Launch Cricket Action Analyzer App](https://cricket-action-analyzer-krkjxxgtuwsvfbiows67ni.streamlit.app/)**

---

## 🏗 System Architecture

```text
               +-------------------+
               |    Input Video    |
               +---------+---------+
                         |
                         v
           +---------------------------+
           |   YOLOv8-Pose + ByteTrack |
           +-------------+-------------+
                         |
                         v
           +---------------------------+
           |    Keypoint Extraction    |
           +-------------+-------------+
                         |
             +-----------+-----------+
             |                       |
             v                       v
  +--------------------+   +-------------------+
  | Biomechanical Engine|   | PyTorch LSTM Model|
  | (Elbow, Knee, Spine)|   | (Legality Check)  |
  +----------+---------+   +---------+---------+
             |                       |
             +-----------+-----------+
                         |
                         v
           +---------------------------+
           | Streamlit Dashboard Video |
           +---------------------------+

## 🛠 Tech Stack

* **Frontend / Dashboard:** [Streamlit](https://streamlit.io)
* **Computer Vision & Pose Tracking:** [Ultralytics YOLOv8](https://docs.ultralytics.com), OpenCV (`opencv-python-headless`), `lapx`
* **Deep Learning Model:** PyTorch (LSTM Sequence Classifier)
* **Mathematical Analytics:** NumPy

---

## 🚀 Getting Started Locally

### Prerequisites
Make sure you have **Python 3.11** and `pip` installed on your machine.

### 1. Clone the Repository
```bash
git clone [https://github.com/SachinDevji/cricket-action-analyzer.git](https://github.com/SachinDevji/cricket-action-analyzer.git)
cd cricket-action-analyzer
2. Set Up Virtual Environment
Bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / MacOS
python3 -m venv venv
source venv/bin/activate
3. Install Dependencies
Bash
pip install -r requirements.txt
4. Run the Streamlit App
Bash
streamlit run app.py
Open http://localhost:8501 in your browser to view the application.

📊 Project Structure
cricket-action-analyzer/
├── app.py                     # Main Streamlit web application
├── train_lstm.py              # PyTorch script for training the LSTM model
├── create_dataset.py          # Keypoint sequence extractor from raw videos
├── generate_keypoints.py      # Pose inference utility functions
├── annotate_video.py          # OpenCV video overlay rendering script
├── plot_diagnostics.py        # Model training curve visualization
├── bowling_lstm_model.pth     # Trained PyTorch LSTM weights
├── requirements.txt           # Python dependencies
├── packages.txt               # Linux C++ libraries for Streamlit Cloud
└── README.md                  # Project documentation
📜 Legal & Compliance Disclaimer
This application provides biomechanical estimates derived from 2D pose estimation algorithms. While inspired by official ICC testing frameworks, results are intended for training assistance, performance feedback, and academic research rather than official regulatory decisions.

👤 Author
Sachin Devji — GitHub Profile
