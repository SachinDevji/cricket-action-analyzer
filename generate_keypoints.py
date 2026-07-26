import os
import cv2
import numpy as np
import warnings
from ultralytics import YOLO

# Suppress PyTorch and OpenCV environment warnings
warnings.filterwarnings("ignore")
os.environ["YOLO_VERBOSE"] = "False"

# Initialize the medium pose model
model = YOLO('yolov8m-pose.pt')

def extract_keypoints_from_pool(video_dir, output_root_dir):
    """
    Scans a folder for videos, dynamically isolates the main bowler in focus 
    (largest bounding box), and saves frame-by-frame 17-joint coordinates.
    """
    video_extensions = ('.mp4', '.avi', '.mov', '.mkv')
    
    if not os.path.exists(video_dir):
        print(f"⚠️ Directory not found: '{video_dir}'")
        return

    video_files = [f for f in os.listdir(video_dir) if f.lower().endswith(video_extensions)]
    
    if not video_files:
        print(f"⚠️ No video files found in '{video_dir}'. Please verify your path.")
        return

    print(f"🚀 Found {len(video_files)} videos. Commencing batch keypoint processing...")

    for video_idx, video_name in enumerate(video_files, 1):
        video_path = os.path.join(video_dir, video_name)
        video_slug = os.path.splitext(video_name)[0]
        video_output_dir = os.path.join(output_root_dir, video_slug)
        os.makedirs(video_output_dir, exist_ok=True)
        
        print(f"\n🎬 [{video_idx}/{len(video_files)}] Processing: {video_name}")
        
        cap = cv2.VideoCapture(video_path)
        frame_idx = 0
        saved_frames_count = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            # Run YOLO Pose with confidence threshold = 0.3 and verbose disabled
            results = model(frame, conf=0.3, verbose=False)
            
            if results and results[0].keypoints is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes.xywh.cpu().numpy()  # Get [x_center, y_center, width, height]
                keypoints_data = results[0].keypoints.xy.cpu().numpy() # Shape: (N, 17, 2)
                
                # DYNAMIC SELECTION: Pick the person with the largest bounding box area (The primary Subject/Bowler)
                areas = boxes[:, 2] * boxes[:, 3]
                primary_idx = np.argmax(areas)
                
                bowler_joints = keypoints_data[primary_idx]
                
                # Verify that valid non-zero keypoints exist for this frame
                if np.count_nonzero(bowler_joints) > 0:
                    frame_txt_path = os.path.join(video_output_dir, f"frame_{frame_idx:05d}.txt")
                    np.savetxt(frame_txt_path, bowler_joints.flatten(), fmt='%.2f', delimiter=',')
                    saved_frames_count += 1
            
            frame_idx += 1
            
        cap.release()
        print(f"✅ Exported keypoints for {saved_frames_count} frames -> '{video_output_dir}'")
        
    print("\n🎉 Batch extraction pipeline complete! All videos successfully processed.")

if __name__ == "__main__":
    INPUT_VIDEOS_FOLDER = "dataset/raw_videos"
    OUTPUT_KEYPOINTS_FOLDER = "dataset/keypoints"
    
    extract_keypoints_from_pool(INPUT_VIDEOS_FOLDER, OUTPUT_KEYPOINTS_FOLDER)