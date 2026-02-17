import argparse
import pandas as pd
import numpy as np
import os
from loguru import logger

def main():
    parser = argparse.ArgumentParser(description="Convert body_joints_positions.csv to .npz format")
    parser.add_argument("--csv_path", type=str, required=True, help="Path to body_joints_positions.csv")
    parser.add_argument("--output_path", type=str, required=True, help="Path to save output .npz file")
    parser.add_argument("--fps", type=float, default=30.0, help="Frame rate of the data")
    args = parser.parse_args()

    if not os.path.exists(args.csv_path):
        logger.error(f"CSV file not found: {args.csv_path}")
        return

    logger.info(f"Reading CSV: {args.csv_path}")
    df = pd.read_csv(args.csv_path)

    # Check format: Long (frame, joint_idx, x, y, z) or Wide?
    # User snippet showed: frame, joint_idx, x_m, y_m, z_m
    required_cols = {'frame', 'joint_idx', 'x_m', 'y_m', 'z_m'}
    if required_cols.issubset(df.columns):
        logger.info("Detected 'Long' format (frame, joint_idx, x, y, z)")
        
        # Sort just in case
        df = df.sort_values(by=['frame', 'joint_idx'])
        
        n_frames = df['frame'].nunique()
        n_joints = df['joint_idx'].nunique()
        
        logger.info(f"Frames: {n_frames}, Joints: {n_joints}")
        
        # Reshape: (Frames, Joints, 3)
        # We can simply extract values if sorted
        # Ensure we have complete data
        expected_rows = n_frames * n_joints
        if len(df) != expected_rows:
            logger.warning(f"Warning: Expected {expected_rows} rows, got {len(df)}. Data might be missing or incomplete.")
            # Pivot is safer
            df_pivot = df.pivot(index='frame', columns='joint_idx', values=['x_m', 'y_m', 'z_m'])
            # df_pivot columns will be MultiIndex: (x_m, 0), (x_m, 1)...
            # We need to construct the 3D array carefully
            
            # Using numpy reshape is faster if data is dense and sorted
            # Let's try to pivot to ensure alignment
            
            # Create separate arrays for x, y, z
            x_arr = df.pivot(index='frame', columns='joint_idx', values='x_m').values
            y_arr = df.pivot(index='frame', columns='joint_idx', values='y_m').values
            z_arr = df.pivot(index='frame', columns='joint_idx', values='z_m').values
            
            global_positions = np.stack([x_arr, y_arr, z_arr], axis=-1)
            
        else:
            # Fast path
            data = df[['x_m', 'y_m', 'z_m']].values
            global_positions = data.reshape(n_frames, n_joints, 3)
            
    else:
        logger.error("Unknown CSV format. Expected columns: frame, joint_idx, x_m, y_m, z_m")
        return

    # Transform coordinates from Camera (Y-down) to Robot (Z-up)
    # Camera: X-right, Y-down, Z-forward
    # Robot: X-forward, Y-left, Z-up
    # Transformation:
    # New X = Old Z
    # New Y = -Old X
    # New Z = -Old Y
    
    logger.info("Transforming coordinates: [x,y,z] -> [z, -x, -y]")
    x = global_positions[:, :, 0].copy()
    y = global_positions[:, :, 1].copy()
    z = global_positions[:, :, 2].copy()
    
    global_positions[:, :, 0] = z      # New X = Old Z
    global_positions[:, :, 1] = -x     # New Y = -Old X
    global_positions[:, :, 2] = -y     # New Z = -Old Y

    # Fix: Overwrite 'root' (index 0, currently at 0,0,0) with hip midpoint
    # SAM3D indices: 1=l_upleg, 18=r_upleg
    logger.info("Synthesizing root motion from hip midpoint (Indices 1 & 18)...")
    hip_midpoint = (global_positions[:, 1, :] + global_positions[:, 18, :]) / 2.0
    global_positions[:, 0, :] = hip_midpoint

    logger.info(f"Final data shape: {global_positions.shape}")

    # Estimate height from T-pose or max extent (usually joint 0 is pelvis, check extremes)
    # Simple heuristic: max(y) - min(y) for standing subject
    # Or sum of limb lengths.
    # For now, let's just use a rough bounding box height of the first frame or average
    # Assuming Y is UP? User said "Y: Down". 
    # "Coordinate System: X: Right, Y: Down, Z: Forward"
    # Wait, Holosoma expects Y-up or Z-up?
    # Most robotics/sims are Z-up. SMPL is Y-up.
    # If Input is Y-down, we might need to convert coordinates!
    
    # Let's check user metadata: "Y: Down, Z: Forward (away)"
    # Standard SMPL is usually Y-up or Z-up depending on tool.
    # We should probably convert to standard Z-up for holosoma (G1 robot is Z-up).
    # But let's stick to preserving data first, retargeter config handles axes usually?
    # Actually, retargeter expects "world joint positions".
    # If the input is Y-down, the character will be upside down.
    
    # ROTATION needed: Y-down -> Z-up
    # X_new = X_old
    # Y_new = -Y_old (Up) ?? No, Y-down means +Y is down. -Y is up.
    # Z_new = Z_old
    # Typically:
    # 3D Graphics (OpenCV/Camera): X-right, Y-down, Z-forward
    # Robotics (MuJoCo/Isaac): X-forward, Y-left, Z-up
    
    # We should ask user or add a flag. For now, let's save raw and let user flip if needed.
    
    # Calculate height (scalar)
    # Just take max extent in the vertical axis (Y or Z)
    # Since we don't know the specific axis mapping for sure yet, let's take max-min of the largest dimension extent
    extent = np.max(global_positions, axis=(0, 1)) - np.min(global_positions, axis=(0, 1))
    height = np.max(extent) # Rough guess
    logger.info(f"Estimated height: {height:.2f} m")

    np.savez(args.output_path, global_joint_positions=global_positions, height=height)
    logger.info(f"Saved .npz to {args.output_path}")

if __name__ == "__main__":
    main()
