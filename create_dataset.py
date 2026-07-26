import os
import numpy as np

KEYPOINTS_ROOT = r"C:\Users\sachi\OneDrive\Desktop\bowling\dataset\keypoints"
OUTPUT_DATASET = r"C:\Users\sachi\OneDrive\Desktop\bowling\dataset\bowling_dataset.npz"

def build_dataset():
    X = []
    y = []
    
    folders = [f for f in os.listdir(KEYPOINTS_ROOT) if os.path.isdir(os.path.join(KEYPOINTS_ROOT, f))]
    
    print(f"📦 Processing {len(folders)} sequences into ML Dataset...")
    
    for folder in folders:
        folder_path = os.path.join(KEYPOINTS_ROOT, folder)
        frame_files = sorted([f for f in os.listdir(folder_path) if f.startswith("frame_")])
        
        if len(frame_files) < 5:
            continue
            
        sequence = []
        for ff in frame_files:
            file_p = os.path.join(folder_path, ff)
            joints = np.loadtxt(file_p, delimiter=',') # Shape (34,)
            sequence.append(joints)
            
        X.append(np.array(sequence, dtype=np.float32))
        
        # GROUND TRUTH: All 27 verified videos are Legal (Label = 0)
        # (For future illegal videos, label would be 1)
        y.append(0) 

    # Save as a single structured binary dataset file
    np.savez(OUTPUT_DATASET, sequences=np.array(X, dtype=object), labels=np.array(y))
    print(f"✅ Dataset built successfully! Saved {len(X)} labeled sequences to '{OUTPUT_DATASET}'")

if __name__ == "__main__":
    build_dataset()