import os
import numpy as np
from scipy.signal import savgol_filter

def calculate_3d_compensated_angle(shoulder, elbow, wrist, max_forearm_len):
    forearm_vec = wrist - elbow
    upperarm_vec = shoulder - elbow
    
    forearm_len_2d = np.linalg.norm(forearm_vec)
    upperarm_len_2d = np.linalg.norm(upperarm_vec)
    
    z_forearm = 0.0
    if max_forearm_len > 0 and forearm_len_2d < max_forearm_len:
        z_forearm = np.sqrt(max(0.0, max_forearm_len**2 - forearm_len_2d**2))
        
    vec_a = np.array([upperarm_vec[0], upperarm_vec[1], 0.0])
    vec_b = np.array([forearm_vec[0], forearm_vec[1], z_forearm])
    
    cosine = np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b) + 1e-6)
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

def analyze_delivery_sequence(keypoints_dir):
    if not os.path.exists(keypoints_dir):
        return False

    frame_files = sorted([f for f in os.listdir(keypoints_dir) if f.startswith("frame_")])
    if len(frame_files) < 3:
        return False

    right_wrist_y_min = 9999
    left_wrist_y_min = 9999
    
    frames_data = []
    for frame_file in frame_files:
        file_path = os.path.join(keypoints_dir, frame_file)
        joints = np.loadtxt(file_path, delimiter=',').reshape(17, 2)
        frames_data.append(joints)
        
        if joints[10][1] > 0: right_wrist_y_min = min(right_wrist_y_min, joints[10][1])
        if joints[9][1] > 0:  left_wrist_y_min = min(left_wrist_y_min, joints[9][1])

    is_right_arm = right_wrist_y_min <= left_wrist_y_min
    s_idx, e_idx, w_idx = (6, 8, 10) if is_right_arm else (5, 7, 9)

    forearm_lengths = [np.linalg.norm(j[w_idx] - j[e_idx]) for j in frames_data if np.all(j[w_idx] > 0)]
    max_forearm_len = np.max(forearm_lengths) if forearm_lengths else 0.0

    raw_angles = []
    delivery_mask = []

    for joints in frames_data:
        s, e, w = joints[s_idx], joints[e_idx], joints[w_idx]
        if np.any(s == 0) or np.any(e == 0) or np.any(w == 0):
            continue
            
        angle = calculate_3d_compensated_angle(s, e, w, max_forearm_len)
        
        # ACTIVE DELIVERY CRITERIA: Wrist must be higher than or near shoulder level (Y-axis decreases upwards)
        is_delivery_frame = (w[1] <= s[1] + 50)  
        
        raw_angles.append(angle)
        delivery_mask.append(is_delivery_frame)

    if len(raw_angles) < 3:
        return False

    # Apply Savitzky-Golay filter to smooth keypoint jitter
    n_points = len(raw_angles)
    if n_points >= 5:
        window_length = min(11, n_points if n_points % 2 != 0 else n_points - 1)
        smoothed_angles = savgol_filter(raw_angles, window_length=window_length, polyorder=2)
    else:
        smoothed_angles = np.array(raw_angles)

    # Filter angles strictly during the delivery phase (arm above shoulder level)
    delivery_angles = [smoothed_angles[i] for i in range(len(smoothed_angles)) if delivery_mask[i]]

    if len(delivery_angles) >= 2:
        max_ext = np.max(delivery_angles)
        min_flex = np.min(delivery_angles)
        true_extension = max_ext - min_flex
    else:
        # Fallback if arm height mask missed: use top 80% straightness frames
        sorted_angles = np.sort(smoothed_angles)
        true_extension = sorted_angles[-1] - sorted_angles[int(len(sorted_angles) * 0.5)]

    print(f"📊 --- {os.path.basename(keypoints_dir)} ---")
    print(f"🔹 Measured Extension: {true_extension:.2f}°")

    if true_extension > 15.0:
        print(f"🚨 ILLEGAL ACTION WARNING: Extension is {true_extension:.2f}°")
        return "illegal"
    else:
        print(f"✅ LEGAL ACTION CONFIRMED: Extension is {true_extension:.2f}°")
        return "legal"

if __name__ == "__main__":
    KEYPOINTS_ROOT = r"C:\Users\sachi\OneDrive\Desktop\bowling\dataset\keypoints"
    if os.path.exists(KEYPOINTS_ROOT):
        folders = [f for f in os.listdir(KEYPOINTS_ROOT) if os.path.isdir(os.path.join(KEYPOINTS_ROOT, f))]
        
        legal_cnt, illegal_cnt = 0, 0
        for f in folders:
            res = analyze_delivery_sequence(os.path.join(KEYPOINTS_ROOT, f))
            if res == "legal": legal_cnt += 1
            elif res == "illegal": illegal_cnt += 1

        print(f"\n🏁 Recalibrated Batch Complete!")
        print(f"📈 Total: {len(folders)} | 🟢 Legal: {legal_cnt} | 🔴 Illegal: {illegal_cnt}")