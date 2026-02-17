
import pandas as pd
import numpy as np
import sys

def inspect_csv(csv_path):
    print(f"--- Inspecting CSV: {csv_path} ---")
    try:
        df = pd.read_csv(csv_path)
        print("Columns:", df.columns.tolist())
        
        if {'x_m', 'y_m', 'z_m'}.issubset(df.columns):
            # Check variance per joint
            # Group by joint_idx and calculate variance of x, y, z
            variances = df.groupby('joint_idx')[['x_m', 'y_m', 'z_m']].var()
            
            print("\nTop 5 moving joints (by max variance):")
            variances['max_var'] = variances.max(axis=1)
            print(variances.sort_values('max_var', ascending=False).head(5))
            
            print("\nTotal variance across all data:", variances[['x_m', 'y_m', 'z_m']].sum().sum())
            
            # Check frame-to-frame movement
            # just take one joint (e.g. 0)
            joint0 = df[df['joint_idx'] == 0].sort_values('frame')
            diffs = joint0[['x_m', 'y_m', 'z_m']].diff().abs().sum(axis=1)
            print(f"\nJoint 0 Avg Frame Diff: {diffs.mean():.6f}")

            if diffs.mean() < 1e-6:
                print("WARNING: Joint 0 is effectively static in CSV!")
        else:
            print("Unknown CSV format")
            
    except Exception as e:
        print(f"Error reading CSV: {e}")

def inspect_npz(npz_path):
    print(f"\n--- Inspecting NPZ: {npz_path} ---")
    try:
        data = np.load(npz_path)
        if 'global_joint_positions' in data:
            joints = data['global_joint_positions'] # (T, J, 3)
            print(f"Shape: {joints.shape}")
            
            # Calculate variance along time axis (axis 0)
            # (J, 3)
            vars_per_joint = np.var(joints, axis=0)
            max_vars = np.max(vars_per_joint, axis=1) # (J,)
            
            print("\nTop 5 moving joints (by max variance):")
            top_indices = np.argsort(max_vars)[::-1][:5]
            for idx in top_indices:
                print(f"Joint {idx}: Var={max_vars[idx]:.6f}")
                
            total_var = np.sum(vars_per_joint)
            print(f"\nTotal variance sum: {total_var:.6f}")
            
            # Check frame diffs for Joint 0
            joint0 = joints[:, 0, :]
            diffs = np.linalg.norm(np.diff(joint0, axis=0), axis=1)
            print(f"\nJoint 0 Avg Frame Diff: {np.mean(diffs):.6f}")
            
            if np.mean(diffs) < 1e-6:
                print("WARNING: Joint 0 is effectively static in NPZ!")
                
        else:
            print("Key 'global_joint_positions' not found")
            print("Keys:", list(data.keys()))
            
    except Exception as e:
        print(f"Error reading NPZ: {e}")

if __name__ == "__main__":
    inspect_csv("src/holosoma_retargeting/holosoma_retargeting/demo_data/sam3d/body_joints_positions.csv")
    inspect_npz("src/holosoma_retargeting/holosoma_retargeting/demo_data/sam3d/body_joints_positions.npz")
