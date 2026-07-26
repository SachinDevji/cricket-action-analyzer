import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO

# ==========================================
# 1. PyTorch Architecture (Matches Trained Weights)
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
# 2. Main Video Processing Function
# ==========================================
def annotate_bowling_video(video_path, output_path, model_path):
    print(f"\n📹 Loading input video: {os.path.basename(video_path)}")
    
    if not os.path.exists(model_path):
        print(f"❌ Model file not found at: {model_path}")
        return

    # Load PyTorch Model
    model = BowlingActionClassifier(input_dim=34, hidden_dim=64, num_classes=2)
    model.load_state_dict(torch.load(model_path))
    model.eval()

    # Load YOLO Pose Detector
    yolo_model = YOLO("yolov8n-pose.pt")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Error opening video file: {video_path}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    raw_sequence = []
    frames = []

    print("🔍 Extracting pose keypoints frame-by-frame...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frames.append(frame)
        results = yolo_model(frame, verbose=False)
        
        joints = np.zeros((17, 2), dtype=np.float32)
        if len(results[0].keypoints) > 0:
            kpts = results[0].keypoints.xy.cpu().numpy()
            if len(kpts) > 0 and len(kpts[0]) == 17:
                joints = kpts[0]
                
        raw_sequence.append(joints.flatten())

    cap.release()

    if len(raw_sequence) < 5:
        print("⚠️ Video too short or no bowler keypoints detected!")
        return

    # Normalize sequence coordinates relative to hip center
    seq_np = np.array(raw_sequence, dtype=np.float32)
    hip_center = (seq_np[:, 22:24] + seq_np[:, 24:26]) / 2.0
    norm_seq = seq_np - np.tile(hip_center, (1, 17))

    # Perform LSTM Inference
    tensor_input = torch.tensor(norm_seq, dtype=torch.float32).unsqueeze(0)
    lengths = torch.tensor([len(norm_seq)])

    with torch.no_grad():
        logits = model(tensor_input, lengths)
        probabilities = torch.softmax(logits, dim=1).numpy()[0]
        prediction = np.argmax(probabilities)

    is_legal = (prediction == 0)
    confidence = probabilities[prediction] * 100

    label_text = f"LEGAL DELIVERY ({confidence:.1f}%)" if is_legal else f"ILLEGAL ACTION ({confidence:.1f}%)"
    box_color = (0, 230, 0) if is_legal else (0, 0, 255) # Green vs Red

    print(f"🎯 Classification Result: {label_text}")
    print("🎨 Rendering annotated HUD frames into output video...")

    # Render HUD Overlays on Output Frames
    for idx, frame in enumerate(frames):
        # Draw HUD Banner on top of video
        cv2.rectangle(frame, (20, 20), (450, 75), (20, 20, 20), -1) # Background bar
        cv2.rectangle(frame, (20, 20), (450, 75), box_color, 2)     # Outer border
        cv2.putText(frame, label_text, (35, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.8, box_color, 2, cv2.LINE_AA)

        # Re-run pose draw for visual skeletal overlay
        kpt_data = raw_sequence[idx].reshape(17, 2)
        if np.any(kpt_data > 0):
            # Draw shoulder-to-wrist arm connections
            connections = [(5, 7), (7, 9), (6, 8), (8, 10)] # Shoulders to wrists
            for p1, p2 in connections:
                pt1, pt2 = kpt_data[p1], kpt_data[p2]
                if np.all(pt1 > 0) and np.all(pt2 > 0):
                    cv2.line(frame, (int(pt1[0]), int(pt1[1])), (int(pt2[0]), int(pt2[1])), box_color, 3)
            
            for pt in kpt_data:
                if np.all(pt > 0):
                    cv2.circle(frame, (int(pt[0]), int(pt[1])), 4, (255, 255, 255), -1)

        out.write(frame)

    out.release()
    print(f"✨ Output video rendered and saved to:\n   👉 {output_path}\n")

def find_first_video(search_dir):
    """Recursively search for any video file in the project folder."""
    valid_exts = ('.mp4', '.avi', '.mov', '.mkv')
    for root, _, files in os.walk(search_dir):
        for file in files:
            if file.lower().endswith(valid_exts):
                return os.path.join(root, file)
    return None

if __name__ == "__main__":
    BASE_DIR = r"C:\Users\sachi\OneDrive\Desktop\bowling"
    MODEL_PATH = os.path.join(BASE_DIR, "bowling_lstm_model.pth")
    OUTPUT_PATH = os.path.join(BASE_DIR, "annotated_output.mp4")

    print(f"🔍 Searching for input videos inside: {BASE_DIR}")
    found_video = find_first_video(BASE_DIR)

    if found_video:
        annotate_bowling_video(found_video, OUTPUT_PATH, MODEL_PATH)
    else:
        print(f"❌ No video files (.mp4, .avi, .mov) were found anywhere inside '{BASE_DIR}'.")
        print("   Please place a video file inside your project directory to test!")