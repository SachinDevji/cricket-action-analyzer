"""Shared video inference for the API; model assets load lazily on first job."""
from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path
from typing import Callable

# Keep Ultralytics settings writable when the API is started without Streamlit.
PROJECT_DIR = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_DIR / ".ultralytics"))
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)

import cv2
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO


class AnalysisError(Exception):
    """A user-correctable video or model setup problem."""


class BowlingActionClassifier(nn.Module):
    def __init__(self, input_dim: int = 34, hidden_dim: int = 64, num_classes: int = 2, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, num_classes))

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return self.fc(hidden[-1])


MODEL_LOCK = threading.Lock()
INFERENCE_LOCK = threading.Lock()
MODELS: tuple[BowlingActionClassifier, YOLO, torch.device] | None = None


def load_models() -> tuple[BowlingActionClassifier, YOLO, torch.device]:
    global MODELS
    with MODEL_LOCK:
        if MODELS is not None:
            return MODELS
        root = Path(__file__).resolve().parent
        classifier_path = Path(os.getenv("CLASSIFIER_MODEL_PATH", root / "bowling_lstm_model.pth"))
        pose_path = Path(os.getenv("POSE_MODEL_PATH", root / "yolov8n-pose.pt"))
        if not classifier_path.is_file():
            raise AnalysisError(f"Classifier weights not found: {classifier_path.name}")
        if not pose_path.is_file():
            raise AnalysisError(f"Pose model not found: {pose_path.name}")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        classifier = BowlingActionClassifier().to(device)
        try:
            classifier.load_state_dict(torch.load(classifier_path, map_location=device, weights_only=True))
        except TypeError:
            classifier.load_state_dict(torch.load(classifier_path, map_location=device))
        classifier.eval()
        MODELS = (classifier, YOLO(str(pose_path)), device)
        return MODELS


def calculate_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = abs(float(radians * 180.0 / np.pi))
    return 360.0 - angle if angle > 180.0 else angle


def analyze_video(
    input_path: Path,
    output_dir: Path,
    progress: Callable[[float, str], None] | None = None,
    bowler_anchor: dict[str, float] | None = None,
) -> tuple[Path, dict]:
    if bowler_anchor is None:
        raise AnalysisError("Select the bowler in the video preview before starting analysis.")
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise AnalysisError("Could not open this video. Try exporting it as MP4 or MOV.")
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
    if width <= 0 or height <= 0:
        cap.release()
        raise AnalysisError("The uploaded video has invalid dimensions.")

    detections_per_frame: list[list[dict]] = []
    frames: list[np.ndarray] = []
    max_arm_flexion = max_spine_bend = 0.0
    knee_angles: list[float] = []
    motion_frames: list[dict[str, float | int | None]] = []
    model, pose_model, device = load_models()
    current = 0
    try:
        with INFERENCE_LOCK:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
                results = pose_model.track(frame, persist=True, tracker="bytetrack.yaml", conf=0.08,
                                            imgsz=int(os.getenv("POSE_IMAGE_SIZE", "1280")), verbose=False)
                elbow_flexion = spine_tilt = knee_angle = None
                detected = results[0].keypoints
                frame_detections: list[dict] = []
                if detected is not None and detected.xy is not None and len(detected) > 0:
                    all_points = detected.xy.cpu().numpy()
                    boxes = results[0].boxes
                    ids = boxes.id.int().cpu().tolist() if boxes is not None and boxes.id is not None else None
                    boxes_xywh = boxes.xywh.cpu().numpy() if boxes is not None else None
                    for idx, points in enumerate(all_points):
                        valid = points[points[:, 0] > 0]
                        if boxes_xywh is not None and idx < len(boxes_xywh):
                            center = boxes_xywh[idx, :2].astype(np.float32)
                        elif len(valid):
                            center = valid.mean(axis=0)
                        else:
                            continue
                        frame_detections.append({"track_id": ids[idx] if ids and idx < len(ids) else None,
                                                 "center": center, "points": points.astype(np.float32)})
                detections_per_frame.append(frame_detections)
                current += 1
                if progress and current % 3 == 0:
                    progress(min(0.72, 0.72 * current / total_frames), "Tracking pose and measuring motion")
    finally:
        cap.release()
    anchor_frame = min(len(frames) - 1, max(0, int(round(float(bowler_anchor.get("time_seconds", 0.0)) * fps))))
    anchor_xy = np.array([float(bowler_anchor["x"]) * width, float(bowler_anchor["y"]) * height], dtype=np.float32)
    # Allow a few adjacent frames around the clicked preview frame in case the
    # detector misses that exact instant, but never substitute another person.
    radius = max(2, int(round(fps * 0.35)))
    candidate_frames = [idx for idx in range(max(0, anchor_frame - radius), min(len(frames), anchor_frame + radius + 1))
                        if detections_per_frame[idx]]
    if not candidate_frames:
        raise AnalysisError("No player was detected near the selected preview frame. Choose a clear frame with the bowler fully visible.")
    anchor_index = min(candidate_frames, key=lambda idx: abs(idx - anchor_frame))
    anchor_candidates = detections_per_frame[anchor_index]
    chosen = min(anchor_candidates, key=lambda item: float(np.linalg.norm(item["center"] - anchor_xy)))
    selected_track_id = chosen["track_id"]
    if selected_track_id is None:
        raise AnalysisError("A stable player track was not available at the selected frame. Choose a nearby frame and try again.")

    raw_sequence: list[np.ndarray] = []
    tracked_count = 0
    for frame_index, frame_detections in enumerate(detections_per_frame):
        match = next((item for item in frame_detections if item["track_id"] == selected_track_id), None)
        if match is None:
            raw_sequence.append(np.zeros(34, dtype=np.float32))
            motion_frames.append({"frame": frame_index, "time_seconds": round(frame_index / fps, 3),
                                  "elbow_flexion": None, "spine_tilt": None, "knee_angle": None})
            continue
        joints = match["points"]
        tracked_count += 1
        rs, re, rw = joints[6], joints[8], joints[10]
        ls, lh, rh = joints[5], joints[11], joints[12]
        lk, la = joints[13], joints[15]
        if np.all(rs > 0) and np.all(re > 0) and np.all(rw > 0):
            elbow_flexion = max(0.0, 180.0 - calculate_angle(rs, re, rw))
            max_arm_flexion = max(max_arm_flexion, elbow_flexion)
        else:
            elbow_flexion = None
        if all(np.all(point > 0) for point in (ls, rs, lh, rh)):
            shoulder_mid, hip_mid = (ls + rs) / 2, (lh + rh) / 2
            spine_tilt = calculate_angle(shoulder_mid, hip_mid, [hip_mid[0], hip_mid[1] - 100])
            max_spine_bend = max(max_spine_bend, spine_tilt)
        else:
            spine_tilt = None
        if all(np.all(point > 0) for point in (lh, lk, la)):
            knee_angle = calculate_angle(lh, lk, la)
            knee_angles.append(knee_angle)
        else:
            knee_angle = None
        raw_sequence.append(joints.flatten())
        motion_frames.append({"frame": frame_index, "time_seconds": round(frame_index / fps, 3),
                              "elbow_flexion": round(elbow_flexion, 2) if elbow_flexion is not None else None,
                              "spine_tilt": round(spine_tilt, 2) if spine_tilt is not None else None,
                              "knee_angle": round(knee_angle, 2) if knee_angle is not None else None})
    if tracked_count < max(5, int(len(frames) * 0.2)):
        raise AnalysisError("The selected bowler was tracked in too few frames. Pick a clearer frame or a clip with the bowler visible longer.")
    if len(raw_sequence) < 5:
        raise AnalysisError("At least five readable video frames are needed for analysis.")

    sequence = np.asarray(raw_sequence, dtype=np.float32)
    hip_center = (sequence[:, 22:24] + sequence[:, 24:26]) / 2.0
    normalized = sequence - np.tile(hip_center, (1, 17))
    tensor = torch.tensor(normalized, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor, torch.tensor([len(normalized)])), dim=1)[0].cpu().numpy()
    prediction = int(np.argmax(probabilities))
    is_legal = prediction == 0
    confidence = float(probabilities[prediction] * 100)
    color = (35, 180, 105) if is_legal else (60, 80, 235)
    raw_writer_path = output_dir / "annotated_raw.mp4"
    writer = cv2.VideoWriter(str(raw_writer_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise AnalysisError("Could not create the annotated video on this machine.")
    connections = [(5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16)]
    try:
        for index, frame in enumerate(frames):
            cv2.rectangle(frame, (18, 18), (min(width - 18, 460), 76), (20, 27, 32), -1)
            label = f"{'LEGAL ACTION' if is_legal else 'ACTION CONCERN'}  |  {confidence:.1f}% model confidence"
            cv2.putText(frame, label, (30, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.67, color, 2, cv2.LINE_AA)
            points = raw_sequence[index].reshape(17, 2)
            for first, second in connections:
                if np.all(points[first] > 0) and np.all(points[second] > 0):
                    cv2.line(frame, tuple(points[first].astype(int)), tuple(points[second].astype(int)), color, 3)
            for point in points:
                if np.all(point > 0):
                    cv2.circle(frame, tuple(point.astype(int)), 4, (245, 248, 245), -1)
            writer.write(frame)
            if progress and index % max(1, len(frames) // 10) == 0:
                progress(0.72 + 0.28 * (index + 1) / len(frames), "Rendering annotated replay")
    finally:
        writer.release()
    writer_path = output_dir / "annotated.mp4"
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run([ffmpeg, "-y", "-i", str(raw_writer_path), "-an", "-c:v", "libx264", "-preset", "fast",
                        "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(writer_path)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        raw_writer_path.unlink(missing_ok=True)
    except Exception:
        # Preserve a playable OpenCV output as a fallback on systems without FFmpeg.
        if not writer_path.exists():
            raw_writer_path.replace(writer_path)
    check = cv2.VideoCapture(str(writer_path))
    playable, _ = check.read()
    check.release()
    if not playable:
        raise AnalysisError("The annotated replay could not be encoded. Install imageio-ffmpeg and reanalyze this clip.")
    metrics = {"is_legal": is_legal, "confidence": round(confidence, 2), "max_arm_flexion": round(float(max_arm_flexion), 2),
               "max_spine_bend": round(float(max_spine_bend), 2), "knee_brace": round(float(np.mean(knee_angles)) if knee_angles else 155.0, 2),
               "frame_count": len(frames), "duration_seconds": round(len(frames) / fps, 2), "fps": round(float(fps), 2),
               "bowler_tracking_coverage": round(tracked_count / len(frames), 4),
               "motion_frames": motion_frames,
               "warning": "2D pose based coaching estimate. Not an official legality assessment."}
    return writer_path, metrics
