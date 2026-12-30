import os
import tempfile
import subprocess
from pathlib import Path

# Ultralytics otherwise writes settings under the user's AppData directory,
# which may be read-only in managed environments. Set this before importing YOLO.
APP_DIR = os.path.dirname(os.path.abspath(__file__))
YOLO_CONFIG_DIR = os.path.join(APP_DIR, ".ultralytics")
os.environ.setdefault("YOLO_CONFIG_DIR", YOLO_CONFIG_DIR)
os.makedirs(os.environ["YOLO_CONFIG_DIR"], exist_ok=True)

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import streamlit as st
from ultralytics import YOLO
from inference import AnalysisError, analyze_video as analyze_selected_video

# ==========================================
# 1. Page Configuration (MUST BE FIRST CALL)
# ==========================================
st.set_page_config(
    page_title="AI Bowling Biomechanics Portal",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 3. Main Page Header
# ==========================================
st.title("🏏 AI Bowling Biomechanics & Action Portal")
st.caption("Powered by YOLOv8 Pose Estimation, Custom Biomechanical Vector Kinematics, and PyTorch LSTM")
st.divider()

# ==========================================
# 4. PyTorch LSTM Architecture
# ==========================================
class BowlingActionClassifier(nn.Module):
    def __init__(self, input_dim=34, hidden_dim=64, num_classes=2, num_layers=2):
        super(BowlingActionClassifier, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes)
        )

    def forward(self, x, lengths):
        packed_input = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, (hn, _) = self.lstm(packed_input)
        return self.fc(hn[-1])

# ==========================================
# 5. Helper Functions
# ==========================================
def calculate_angle(a, b, c):
    """Calculates 2D angle (in degrees) between three joint points."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360.0 - angle
    return angle

def convert_to_h264(input_path, output_path):
    """Re-encodes video to H.264 format so browsers and Streamlit can play it natively."""
    try:
        cmd = ["ffmpeg", "-y", "-i", input_path, "-vcodec", "libx264", "-pix_fmt", "yuv420p", output_path]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return True
    except Exception:
        pass

    try:
        import imageio
        reader = imageio.get_reader(input_path)
        meta = reader.get_meta_data()
        fps = meta.get('fps', 30)
        writer = imageio.get_writer(output_path, fps=fps, codec='libx264')
        for frame in reader:
            writer.append_data(frame)
        writer.close()
        reader.close()
        return True
    except Exception as e:
        st.warning(f"Video transcoding notice: {e}")
        return False

def generate_report_text(metrics):
    """Generates plain text downloadable report."""
    status_str = "LEGAL ACTION" if metrics["is_legal"] else "ILLEGAL ACTION"
    report = f"""==================================================
AI BOWLING BIOMECHANICS & ACTION LEGALITY REPORT
==================================================

1. OVERALL EVALUATION
---------------------
Classification Status: {status_str}
Model Confidence:      {metrics['confidence']:.2f}%
Analyzed Frames:       {metrics['frame_count']} frames

2. BIOMECHANICAL METRICS
------------------------
Max Arm Flexion Angle:  {metrics['max_arm_flexion']:.1f}° (ICC Limit: <= 15.0°)
Max Spine Lateral Tilt: {metrics['max_spine_bend']:.1f}°
Front Knee Brace Angle: {metrics['knee_brace']:.1f}°

3. COMPLIANCE ASSESSMENT
------------------------
"""
    if metrics["max_arm_flexion"] <= 15.0 and metrics["is_legal"]:
        report += "Elbow Extension: Within permissible range.\n"
    else:
        report += "Elbow Extension: Potential excessive extension detected.\n"

    report += f"""
4. RECOMMENDED DRILLS
---------------------
"""
    if not metrics["is_legal"]:
        report += "- Wall-Braced Arm Path Drill\n- Straight-Arm Throwing Progression\n- Core Alignment Drills\n"
    else:
        report += "- Maintain Front-Leg Brace Lock\n- Continue Consistent High-Arm Release Drive\n"

    report += "\n==================================================\n"
    return report

# ==========================================
# 6. Model Loader
# ==========================================
@st.cache_resource
def load_models(model_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = BowlingActionClassifier(input_dim=34, hidden_dim=64, num_classes=2)
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
    else:
        st.error(f"⚠️ Model file '{model_path}' not found! Please ensure it is present in the root directory.")

    yolo_model = YOLO("yolov8n-pose.pt")
    return model, yolo_model

# ==========================================
# 7. Video Processing Pipeline
# ==========================================
def process_video(input_path, model_path):
    model, yolo_model = load_models(model_path)
    
    cap = cv2.VideoCapture(input_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30

    temp_raw = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
    temp_h264 = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_raw, fourcc, fps, (width, height))

    raw_sequence = []
    frames = []
    
    max_arm_flexion = 0.0
    max_spine_bend = 0.0
    front_knee_angles = []

    progress_bar = st.progress(0, text="🔍 Tracking bowler & extracting pose keypoints...")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    current_frame = 0

    bowler_track_id = None
    prev_bowler_center = None

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frames.append(frame)
        
        results = yolo_model.track(frame, persist=True, tracker="bytetrack.yaml")
        joints = np.zeros((17, 2), dtype=np.float32)
        
        if len(results[0].keypoints) > 0 and results[0].keypoints.xy is not None:
            all_kpts = results[0].keypoints.xy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist() if (results[0].boxes is not None and results[0].boxes.id is not None) else None
            selected_idx = -1

            if len(all_kpts) > 0:
                if bowler_track_id is not None and track_ids is not None and bowler_track_id in track_ids:
                    selected_idx = track_ids.index(bowler_track_id)
                elif prev_bowler_center is not None:
                    min_dist = float('inf')
                    for idx, kpt in enumerate(all_kpts):
                        valid_pt_indices = np.where(kpt[:, 0] > 0)[0]
                        if len(valid_pt_indices) > 0:
                            center = np.mean(kpt[valid_pt_indices], axis=0)
                            dist = np.linalg.norm(center - prev_bowler_center)
                            if dist < min_dist:
                                min_dist = dist
                                selected_idx = idx
                if selected_idx == -1:
                    min_y = float('inf')
                    for idx, kpt in enumerate(all_kpts):
                        valid_pt_indices = np.where(kpt[:, 0] > 0)[0]
                        if len(valid_pt_indices) > 0:
                            avg_y = np.mean(kpt[valid_pt_indices, 1])
                            if avg_y < min_y:
                                min_y = avg_y
                                selected_idx = idx

                if selected_idx != -1 and selected_idx < len(all_kpts):
                    joints = all_kpts[selected_idx]
                    
                    if track_ids is not None and selected_idx < len(track_ids):
                        bowler_track_id = track_ids[selected_idx]
                    
                    valid_pt_indices = np.where(joints[:, 0] > 0)[0]
                    if len(valid_pt_indices) > 0:
                        prev_bowler_center = np.mean(joints[valid_pt_indices], axis=0)

                # Joint Calculations
                r_shoulder, r_elbow, r_wrist = joints[6], joints[8], joints[10]
                l_shoulder, l_hip, r_hip = joints[5], joints[11], joints[12]
                l_knee, l_ankle = joints[13], joints[15]
                
                if np.all(r_shoulder > 0) and np.all(r_elbow > 0) and np.all(r_wrist > 0):
                    arm_angle = calculate_angle(r_shoulder, r_elbow, r_wrist)
                    flexion = 180.0 - arm_angle
                    if flexion > max_arm_flexion:
                        max_arm_flexion = flexion

                if np.all(l_shoulder > 0) and np.all(r_shoulder > 0) and np.all(l_hip > 0) and np.all(r_hip > 0):
                    shoulder_mid = (l_shoulder + r_shoulder) / 2.0
                    hip_mid = (l_hip + r_hip) / 2.0
                    vertical_pt = [hip_mid[0], hip_mid[1] - 100]
                    spine_angle = calculate_angle(shoulder_mid, hip_mid, vertical_pt)
                    if spine_angle > max_spine_bend:
                        max_spine_bend = spine_angle

                if np.all(l_hip > 0) and np.all(l_knee > 0) and np.all(l_ankle > 0):
                    knee_angle = calculate_angle(l_hip, l_knee, l_ankle)
                    front_knee_angles.append(knee_angle)

        raw_sequence.append(joints.flatten())
        current_frame += 1
        progress_bar.progress(min(current_frame / total_frames, 1.0), text="🔍 Biomechanical motion processing...")

    cap.release()

    if len(raw_sequence) < 5:
        st.error("⚠️ Unable to extract motion keypoints from video file.")
        return None, None

    seq_np = np.array(raw_sequence, dtype=np.float32)
    hip_center = (seq_np[:, 22:24] + seq_np[:, 24:26]) / 2.0
    norm_seq = seq_np - np.tile(hip_center, (1, 17))

    tensor_input = torch.tensor(norm_seq, dtype=torch.float32).unsqueeze(0)
    lengths = torch.tensor([len(norm_seq)])

    with torch.no_grad():
        logits = model(tensor_input, lengths)
        probabilities = torch.softmax(logits, dim=1).numpy()[0]
        prediction = np.argmax(probabilities)

    is_legal = (prediction == 0)
    confidence = probabilities[prediction] * 100

    label_text = f"LEGAL DELIVERY ({confidence:.1f}%)" if is_legal else f"ILLEGAL ACTION ({confidence:.1f}%)"
    box_color = (0, 230, 0) if is_legal else (0, 0, 255)

    for idx, frame in enumerate(frames):
        cv2.rectangle(frame, (20, 20), (450, 75), (20, 20, 20), -1)
        cv2.rectangle(frame, (20, 20), (450, 75), box_color, 2)
        cv2.putText(frame, label_text, (35, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.8, box_color, 2, cv2.LINE_AA)

        kpt_data = raw_sequence[idx].reshape(17, 2)
        if np.any(kpt_data > 0):
            connections = [(5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16)]
            for p1, p2 in connections:
                pt1, pt2 = kpt_data[p1], kpt_data[p2]
                if np.all(pt1 > 0) and np.all(pt2 > 0):
                    cv2.line(frame, (int(pt1[0]), int(pt1[1])), (int(pt2[0]), int(pt2[1])), box_color, 3)
            for pt in kpt_data:
                if np.all(pt > 0):
                    cv2.circle(frame, (int(pt[0]), int(pt[1])), 4, (255, 255, 255), -1)

        out.write(frame)

    out.release()
    progress_bar.empty()

    success = convert_to_h264(temp_raw, temp_h264)
    final_video_path = temp_h264 if success else temp_raw
    avg_knee_brace = np.mean(front_knee_angles) if front_knee_angles else 155.0

    analysis_results = {
        "is_legal": is_legal,
        "confidence": confidence,
        "max_arm_flexion": max_arm_flexion,
        "max_spine_bend": max_spine_bend,
        "knee_brace": avg_knee_brace,
        "frame_count": len(frames)
    }

    return final_video_path, analysis_results

# ==========================================
# 8. Main App Interface
# ==========================================
MODEL_PATH = "bowling_lstm_model.pth"

def detect_bowler_candidates(input_path, time_seconds):
    _, pose_model = load_models(MODEL_PATH)
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0, time_seconds) * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None, []
    result = pose_model.predict(frame, conf=0.08, imgsz=int(os.getenv("POSE_IMAGE_SIZE", "1280")), verbose=False)[0]
    candidates = []
    if result.keypoints is not None and result.keypoints.xy is not None:
        points = result.keypoints.xy.cpu().numpy()
        boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else []
        for index, person_points in enumerate(points):
            if index < len(boxes):
                x1, y1, x2, y2 = boxes[index]
            else:
                valid = person_points[person_points[:, 0] > 0]
                if not len(valid):
                    continue
                x1, y1 = valid.min(axis=0)
                x2, y2 = valid.max(axis=0)
            candidates.append({"center": [float((x1 + x2) / 2 / frame.shape[1]), float((y1 + y2) / 2 / frame.shape[0])],
                               "box": [int(x1), int(y1), int(x2), int(y2)]})
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (50, 220, 120), 2)
            cv2.putText(frame, f"PLAYER {len(candidates)}", (int(x1), max(25, int(y1) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 220, 120), 2, cv2.LINE_AA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), candidates


def process_video_selected(input_path, bowler_anchor):
    progress_bar = st.progress(0, text="Tracking the selected bowler and measuring motion...")
    try:
        def update_progress(value, stage):
            progress_bar.progress(min(1.0, max(0.0, value)), text=stage)
        output_path, metrics = analyze_selected_video(Path(input_path), Path(tempfile.mkdtemp(prefix="bowling-analysis-")), update_progress, bowler_anchor)
        return str(output_path), metrics
    except AnalysisError as exc:
        st.error(str(exc))
        return None, None
    finally:
        progress_bar.empty()

uploaded_file = st.file_uploader("Upload Bowling Delivery Clip (.mp4, .mov, .avi)", type=["mp4", "mov", "avi"])

if uploaded_file is not None:
    upload_key = f"{uploaded_file.name}:{uploaded_file.size}"
    if st.session_state.get("bowling_upload_key") != upload_key:
        temp_input_path = tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix or ".mp4").name
        with open(temp_input_path, "wb") as f:
            f.write(uploaded_file.getvalue())
        st.session_state["bowling_upload_key"] = upload_key
        st.session_state["bowling_upload_path"] = temp_input_path
        st.session_state.pop("bowling_candidates", None)
    temp_input_path = st.session_state["bowling_upload_path"]

    col_orig, col_proc = st.columns(2)

    with col_orig:
        st.subheader("📹 Input Delivery Video")
        st.video(temp_input_path)

    video_cap = cv2.VideoCapture(temp_input_path)
    clip_duration = (video_cap.get(cv2.CAP_PROP_FRAME_COUNT) / (video_cap.get(cv2.CAP_PROP_FPS) or 30)) if video_cap.isOpened() else 1
    video_cap.release()
    selection_time = st.slider("Choose a clear frame with the bowler visible", min_value=0.0,
                               max_value=max(0.1, float(clip_duration)), value=0.0, step=0.1,
                               help="Pause near the run-up or delivery, then detect and select the bowler.")
    if st.button("🔎 Find players in this frame"):
        preview, candidates = detect_bowler_candidates(temp_input_path, selection_time)
        st.session_state["bowling_candidates"] = {"time": selection_time, "preview": preview, "items": candidates}

    candidate_state = st.session_state.get("bowling_candidates")
    bowler_anchor = None
    if candidate_state and abs(candidate_state["time"] - selection_time) < 0.05:
        if candidate_state["preview"] is not None:
            st.image(candidate_state["preview"], caption="Choose the player who is bowling. Green boxes are detected people.", use_container_width=True)
        if candidate_state["items"]:
            st.caption(f"Detected {len(candidate_state['items'])} player candidate(s) in this frame.")
            if len(candidate_state["items"]) == 1:
                st.warning("Only one player was detected here. Try a different frame where the players are larger and clearly visible.")
            labels = [f"Player {index + 1} · x={item['center'][0]:.0%}, y={item['center'][1]:.0%}"
                      for index, item in enumerate(candidate_state["items"])]
            selected_person = st.selectbox("Which detected player is the bowler?", range(len(labels)), format_func=lambda index: labels[index])
            bowler_anchor = {"x": candidate_state["items"][selected_person]["center"][0],
                             "y": candidate_state["items"][selected_person]["center"][1],
                             "time_seconds": selection_time}
            st.caption("Only this selected player track will be used for the skeleton, motion measurements, and classifier.")
        else:
            st.warning("No people were detected in that frame. Move the slider to a clearer frame and try again.")
    else:
        st.info("Choose a frame, select **Find players in this frame**, then pick the bowler before analyzing.")

    if st.button("🚀 Analyze Action & Generate Biomechanics Report", type="primary", disabled=bowler_anchor is None):
        with st.spinner("Analyzing joint trajectories and evaluating action legalities..."):
            annotated_video_path, metrics = process_video_selected(temp_input_path, bowler_anchor)

        if annotated_video_path and metrics:
            with col_proc:
                st.subheader("🎯 Skeletal Overlay Output")
                st.video(annotated_video_path)

            st.divider()

            if metrics["is_legal"]:
                st.success(f"### ✅ LEGAL BOWLING ACTION DETECTED (Confidence: {metrics['confidence']:.1f}%)")
            else:
                st.error(f"### 🚨 ILLEGAL ACTION DETECTED (Confidence: {metrics['confidence']:.1f}%)")

            # Metrics Row
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("🦾 Max Arm Flexion", f"{metrics['max_arm_flexion']:.1f}°", delta="≤ 15.0° ICC Limit", delta_color="normal" if metrics['max_arm_flexion'] <= 15 else "inverse")
            m2.metric("📐 Max Lateral Spine Bend", f"{metrics['max_spine_bend']:.1f}°")
            m3.metric("🦵 Knee Brace Angle", f"{metrics['knee_brace']:.1f}°")
            m4.metric("🎞️ Sequence Length", f"{metrics['frame_count']} frames")

            # Download Report
            st.markdown("### 📄 Biomechanical Report Export")
            report_data = generate_report_text(metrics)
            
            st.download_button(
                label="📥 Download Full Biomechanical Analysis Report (.txt)",
                data=report_data,
                file_name="bowling_biomechanics_report.txt",
                mime="text/plain"
            )

            st.markdown("### 📊 Detailed Biomechanical Assessment")

            tab1, tab2, tab3 = st.tabs(["📋 Compliance Summary", "🏋️ Coaching & Technical Drills", "📉 Metric Reference Table"])

            with tab1:
                st.markdown("#### Elbow Extension Compliance")
                st.write(f"Estimated maximum extension flex: **{metrics['max_arm_flexion']:.1f}°**")
                
                st.markdown("#### Status:")
                if metrics["max_arm_flexion"] > 15.0 or not metrics["is_legal"]:
                    st.write("Potential excessive extension detected.")
                else:
                    st.write("Within permissible range.")
                
                st.markdown("#### Model Confidence:")
                st.write(f"**{metrics['confidence']:.0f}%**")
                st.caption("Generated from monocular 2D pose tracking. Not an official ICC laboratory biomechanics certificate.")

            with tab2:
                st.markdown("#### Technical Coaching Guidance")
                if not metrics["is_legal"]:
                    st.warning("**Recommended Corrective Drills:**")
                    st.markdown("""
                    1. **Wall-Braced Arm Path Drill:** Practice release movement with shoulder against a soft wall to prevent early elbow flexion.
                    2. **Straight-Arm Throwing Progression:** Focus on shoulder axis rotation rather than elbow joint drive.
                    3. **Core Alignment Drills:** Reduce lateral trunk tilt during delivery stride to stabilize upper body kinematics.
                    """)
                else:
                    st.info("**Maintenance Guidance:**")
                    st.markdown("""
                    1. **Maintain Front-Leg Brace:** Focus on strong front knee lock for maximum energy transfer.
                    2. **Keep Consistent High-Arm Release:** Continue driving through the delivery stride without premature joint flexion.
                    """)

            with tab3:
                df_metrics = pd.DataFrame({
                    "Biomechanical Feature": ["Elbow Flexion Extension", "Spine Lateral Tilt", "Front Knee Brace"],
                    "Measured Value": [f"{metrics['max_arm_flexion']:.1f}°", f"{metrics['max_spine_bend']:.1f}°", f"{metrics['knee_brace']:.1f}°"],
                    "Standard Range": ["0.0° - 15.0°", "10.0° - 35.0°", "140.0° - 175.0°"],
                    "Status": [
                        "Pass" if metrics['max_arm_flexion'] <= 15 else "Exceeded Limit",
                        "Normal Range",
                        "Optimal Lock" if metrics['knee_brace'] >= 140 else "Flexed Knee"
                    ]
                })
                st.dataframe(df_metrics, use_container_width=True)

            st.caption(f"Bowler tracking coverage: {metrics['bowler_tracking_coverage']:.0%}. Frames where the selected track was not visible are left without a skeleton.")
