import os
import numpy as np

def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    ba = a - b
    bc = c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))

def run_diagnostics(keypoints_dir):
    frame_files = sorted([f for f in os.listdir(keypoints_dir) if f.startswith("frame_")])
    if not frame_files:
        print("No files found.")
        return

    print("Index | Frame File | Raw Right Elbow Angle")
    print("-" * 45)
    
    # Print out every 5th frame to check the structural progression of the data
    for idx, frame_file in enumerate(frame_files):
        if idx % 5 == 0 or idx > 240: # Show the full sequence near the end
            file_path = os.path.join(keypoints_dir, frame_file)
            flat_coords = np.loadtxt(file_path, delimiter=',')
            joints = flat_coords.reshape(17, 2)
            
            angle = calculate_angle(joints[6], joints[8], joints[10])
            print(f"{idx:5d} | {frame_file} | {angle:.2f}°")

if __name__ == "__main__":
    TARGET_FOLDER = r"C:\Users\sachi\OneDrive\Desktop\bowling\dataset\keypoints\1000153060"
    run_diagnostics(TARGET_FOLDER)