
import numpy as np
import sys
import os

# Add src to path to import config
sys.path.insert(0, os.path.abspath("src/holosoma_retargeting/holosoma_retargeting"))
from config_types.data_type import SAM3D_DEMO_JOINTS

def inspect_z_heights(npz_path):
    print(f"Loading {npz_path}...")
    data = np.load(npz_path)
    joints = data['global_joint_positions'] # (T, J, 3)
    
    # Mean Z per joint
    mean_z = np.mean(joints[:, :, 2], axis=0)
    
    print("\n--- Top 10 Lowest Joints (Potential Feet) ---")
    sorted_indices = np.argsort(mean_z)
    for i in range(10):
        idx = sorted_indices[i]
        name = SAM3D_DEMO_JOINTS[idx] if idx < len(SAM3D_DEMO_JOINTS) else "UNKNOWN"
        print(f"Index {idx}: Mean Z = {mean_z[idx]:.4f} m (Name: {name})")
        
    print("\n--- Current Foot Mapping Check ---")
    # 'l_ball', 'r_ball'
    for foot_name in ['l_ball', 'r_ball']:
        if foot_name in SAM3D_DEMO_JOINTS:
            idx = SAM3D_DEMO_JOINTS.index(foot_name)
            z_val = mean_z[idx] if idx < len(mean_z) else float('nan')
            print(f"Mapped {foot_name} (Index {idx}): Mean Z = {z_val:.4f} m")
        else:
            print(f"{foot_name} not found in SAM3D_DEMO_JOINTS")

if __name__ == "__main__":
    inspect_z_heights("src/holosoma_retargeting/holosoma_retargeting/demo_data/sam3d/body_joints_positions.npz")
