#!/usr/bin/env python3
"""
Real-time webcam retargeting to G1 robot.

Usage:
    python scripts/live_robot_retarget.py --source 0
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import threading

# Add holosoma_retargeting src to path
# scripts/ -> .. -> src / ...
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RETARGETING_ROOT = PROJECT_ROOT / "src" / "holosoma_retargeting" / "holosoma_retargeting"
sys.path.insert(0, str(RETARGETING_ROOT))
sys.path.insert(0, str(RETARGETING_ROOT / "src"))

try:
    from src.interaction_mesh_retargeter import InteractionMeshRetargeter
    from src.utils import (
        get_adjacency_list,
        calculate_laplacian_coordinates,
        create_interaction_mesh,
    )
    from config_types import data_type
    from config_types.robot import RobotConfig
    from config_types.data_type import MotionDataConfig
    from types import SimpleNamespace
except ImportError as e:
    print(f"Error importing retargeting modules: {e}")
    print(f"Checked paths: {sys.path}")
    sys.exit(1)

# Helper to create task constants without full Tyro CLI
def create_task_constants(robot_urdf):
    robot_cfg = RobotConfig(robot_type="g1", robot_urdf_file=str(robot_urdf))
    motion_cfg = MotionDataConfig(data_format="sam3d", robot_type="g1")

    constants = SimpleNamespace()
    
    # Copy robot config (Uppercased properties)
    for attr in dir(robot_cfg):
        if attr.isupper() and not attr.startswith("_"):
             setattr(constants, attr, getattr(robot_cfg, attr))

    # Copy motion config legacy constants
    for attr, val in motion_cfg.legacy_constants().items():
        setattr(constants, attr, val)
        
    # Task specific (robot_only)
    constants.OBJECT_NAME = "ground"
    constants.OBJECT_URDF_FILE = None
    constants.OBJECT_MESH_FILE = None
    
    return constants

# MediaPipe Setup
try:
    import mediapipe.python.solutions.pose as mp_pose_module
    import mediapipe.python.solutions.drawing_utils as mp_drawing_module
    mp_pose = mp_pose_module
    mp_drawing = mp_drawing_module
except ImportError:
    try:
        import mediapipe.solutions.pose as mp_pose
        import mediapipe.solutions.drawing_utils as mp_drawing
    except ImportError:
        import mediapipe as mp
        mp_pose = mp.solutions.pose
        mp_drawing = mp.solutions.drawing_utils


# ─────────────────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def create_ground_points(x_range, y_range, size):
    """Create a grid of ground points."""
    x = np.linspace(x_range[0], x_range[1], size)
    y = np.linspace(y_range[0], y_range[1], size)
    xx, yy = np.meshgrid(x, y)
    zz = np.zeros_like(xx)
    return np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)

# ─────────────────────────────────────────────────────────────────────────────
# MAPPING LOGIC
# ─────────────────────────────────────────────────────────────────────────────

# MediaPipe Indices
MP_NOSE = 0
MP_LEFT_SHOULDER = 11
MP_RIGHT_SHOULDER = 12
MP_LEFT_ELBOW = 13
MP_RIGHT_ELBOW = 14
MP_LEFT_WRIST = 15
MP_RIGHT_WRIST = 16
MP_LEFT_HIP = 23
MP_RIGHT_HIP = 24
MP_LEFT_KNEE = 25
MP_RIGHT_KNEE = 26
MP_LEFT_ANKLE = 27
MP_RIGHT_ANKLE = 28
MP_LEFT_FOOT_INDEX = 31
MP_RIGHT_FOOT_INDEX = 32

# SAM3D Indices (from data_type.py)
SAM3D_JOINTS = data_type.SAM3D_DEMO_JOINTS
SAM3D_IDX = {name: i for i, name in enumerate(SAM3D_JOINTS)}

def get_idx(name, default):
    return SAM3D_IDX.get(name, default)

idx_l_upleg = get_idx("l_upleg", 1)
idx_l_lowleg = get_idx("l_lowleg", 2)
idx_l_foot = get_idx("l_foot", 3)
idx_l_ball = get_idx("l_ball", 7)
idx_r_upleg = get_idx("r_upleg", 17)
idx_r_lowleg = get_idx("r_lowleg", 18)
idx_r_foot = get_idx("r_foot", 19)
idx_r_ball = get_idx("r_ball", 23)
idx_l_uparm = get_idx("l_uparm", 74)
idx_l_lowarm = get_idx("l_lowarm", 75)
idx_l_wrist = get_idx("l_wrist", 77)
idx_r_uparm = get_idx("r_uparm", 38)
idx_r_lowarm = get_idx("r_lowarm", 39)
idx_r_wrist = get_idx("r_wrist", 41)
idx_c_head = get_idx("c_head", 112)
idx_root = get_idx("root", 0)


# ─────────────────────────────────────────────────────────────────────────────
# FILTERS
# ─────────────────────────────────────────────────────────────────────────────

class LowPassFilter:
    def __init__(self, alpha=0.6):
        self.prev = None
        self.alpha = alpha
    
    def __call__(self, x):
        if self.prev is None:
            self.prev = x
            return x
        # x is current reading
        filtered = self.alpha * x + (1 - self.alpha) * self.prev
        self.prev = filtered
        return filtered

def landmarks_to_world(landmarks, frame_width, frame_height):
    pts = np.zeros((33, 3))
    for i, lm in enumerate(landmarks):
        pts[i, 0] = lm.x * frame_width
        pts[i, 1] = lm.y * frame_height
        pts[i, 2] = lm.z * frame_width
    
    # Scale based on full body height (Nose to Ankles)
    # G1 is approx 1.3 meters tall.
    # We map the detected human height to ~1.28m to ensure reachability.
    
    p_nose = pts[MP_NOSE]
    p_ankles = (pts[MP_LEFT_ANKLE] + pts[MP_RIGHT_ANKLE]) / 2.0
    
    current_h = np.linalg.norm(p_nose - p_ankles)
    if current_h < 10.0: # Detection noise or too far
        scale = 0.005 # Fallback
    else:
        scale = 1.28 / current_h
        
    pts *= scale
    return pts

def mediapipe_to_sam3d(mp_pts):
    sam3d = np.zeros((len(SAM3D_JOINTS), 3))
    
    # Direct mapping
    sam3d[idx_l_upleg] = mp_pts[MP_LEFT_HIP]
    sam3d[idx_l_lowleg] = mp_pts[MP_LEFT_KNEE]
    sam3d[idx_l_foot] = mp_pts[MP_LEFT_ANKLE]
    sam3d[idx_l_ball] = mp_pts[MP_LEFT_FOOT_INDEX]
    
    sam3d[idx_r_upleg] = mp_pts[MP_RIGHT_HIP]
    sam3d[idx_r_lowleg] = mp_pts[MP_RIGHT_KNEE]
    sam3d[idx_r_foot] = mp_pts[MP_RIGHT_ANKLE]
    sam3d[idx_r_ball] = mp_pts[MP_RIGHT_FOOT_INDEX]
    
    sam3d[idx_l_uparm] = mp_pts[MP_LEFT_SHOULDER]
    sam3d[idx_l_lowarm] = mp_pts[MP_LEFT_ELBOW]
    sam3d[idx_l_wrist] = mp_pts[MP_LEFT_WRIST]
    
    sam3d[idx_r_uparm] = mp_pts[MP_RIGHT_SHOULDER]
    sam3d[idx_r_lowarm] = mp_pts[MP_RIGHT_ELBOW]
    sam3d[idx_r_wrist] = mp_pts[MP_RIGHT_WRIST]
    
    sam3d[idx_c_head] = mp_pts[MP_NOSE]
    
    # Root
    sam3d[idx_root] = (mp_pts[MP_LEFT_HIP] + mp_pts[MP_RIGHT_HIP]) / 2.0
    
    # Transform to Robot Frame: [x,y,z] -> [z, -x, -y]
    final = np.zeros_like(sam3d)
    final[:, 0] = sam3d[:, 2]
    final[:, 1] = -sam3d[:, 0]
    final[:, 2] = -sam3d[:, 1]
    
    return final


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Live Webcam Retargeting")
    parser.add_argument("--source", default="0", help="Webcam index or video file")
    parser.add_argument("--robot-urdf", 
                       default=str(RETARGETING_ROOT / "models/g1/g1_29dof.urdf"),
                       help="Path to robot URDF")
    args = parser.parse_args()

    # 1. Setup Task Constants
    print("Loading Task Constants...")
    task_constants = create_task_constants(args.robot_urdf)

    # 2. Initialize Retargeter
    print("Initializing InteractionMeshRetargeter (this may take a few seconds)...")
    retargeter = InteractionMeshRetargeter(
        task_constants=task_constants,
        object_urdf_path=None,
        visualize=True,
        step_size=0.1,  # Conservative step size for stability
        debug=False,
    )
    
    # 3. Setup Ground Points
    # Reduced size for performance (Delaunay is O(N log N) or worse)
    ground_pts = create_ground_points((-1.0, 1.0), (-1.0, 1.0), 6) # 6x6 = 36 points
    ground_pts_demo = ground_pts.copy()
    
    # 4. Initialize State
    q_current = np.zeros(retargeter.nq)
    # Default pose: floating base at ~0.79m, upright
    q_current[0] = 0.0  # x
    q_current[1] = 0.0  # y
    q_current[2] = 0.79 # z
    q_current[3] = 1.0  # qw
    q_current[4] = 0.0  # qx
    q_current[5] = 0.0  # qy
    q_current[6] = 0.0  # qz
    
    # Pre-compute mapped indices for interaction mesh
    smpl_indices = [SAM3D_IDX.get(name) for name in task_constants.JOINTS_MAPPING]
    # Filter out None if any mapping is missing (should not happen for sam3d/g1)
    smpl_indices = [i for i in smpl_indices if i is not None]
    
    # Helper to find root index in the mapped subset
    # JOINTS_MAPPING order for G1 starts with 'root'? No, let's check.
    # We'll just use the full sam3d_pts to normalize.

    # 5. Webcam Loop
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error opening source: {source}")
        sys.exit(1)

    print("\n" + "="*60)
    print(" LIVE RETARGETING STARTED ")
    print(" Press 'q' in the camera window to exit.")
    print("="*60 + "\n")
    
    # Initialize Viser robot to default
    robot_dof = len(retargeter.viser_robot.get_actuated_joint_limits())
    retargeter.viser_robot.update_cfg(q_current[7:])
    retargeter.robot_base.position = q_current[0:3]
    retargeter.robot_base.wxyz = q_current[3:7]

    with mp_pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        model_complexity=1,
        smooth_landmarks=True
    ) as pose:
        
        # Initialize Filter
        lp_filter = LowPassFilter(alpha=0.6)
        
        while True:
            t0 = time.time()
            ret, frame = cap.read()
            if not ret: break
            
            # Flip for mirror effect
            frame = cv2.flip(frame, 1)
            
            # MediaPipe
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)

            if results.pose_landmarks:
                # 1. Extract & Map
                mp_pts_raw = landmarks_to_world(results.pose_landmarks.landmark, frame.shape[1], frame.shape[0])
                
                # Apply Temporal Filter
                mp_pts = lp_filter(mp_pts_raw)
                
                sam3d_pts = mediapipe_to_sam3d(mp_pts)
                
                # 2. Normalize Pose (Anchor to World)
                # Shift Z so lowest point is at 0 (floor)
                min_z = np.min(sam3d_pts[:, 2])
                sam3d_pts[:, 2] -= min_z
                
                # Shift XY so Root is at (0,0)
                root_xy = sam3d_pts[idx_root, :2].copy()
                sam3d_pts[:, :2] -= root_xy
                
                # 3. Prepare Retargeting Inputs
                human_mapped = sam3d_pts[smpl_indices]
                
                # 4. Create mesh with current human pose + static ground
                # Note: InteractionMeshRetargeter expects 15 human joints (ordered by JOINTS_MAPPING) 
                # concatenated with object points.
                vertices, tetrahedra = create_interaction_mesh(np.vstack([human_mapped, ground_pts_demo]))
                
                adj_list = get_adjacency_list(tetrahedra, len(vertices))
                target_laplacian = calculate_laplacian_coordinates(vertices, adj_list)
                
                # 4. Solve (Warm-started)
                # Foot sticking check: simplistic (always false for now in live mode)
                foot_sticking = {k: False for k in task_constants.FOOT_STICKING_LINKS}

                try:
                    q_new, cost = retargeter.iterate(
                        q_locked=q_current, 
                        q_n=q_current,
                        q_t_last=q_current,
                        target_laplacian=target_laplacian,
                        adj_list=adj_list,
                        obj_pts_local=ground_pts, 
                        foot_sticking=foot_sticking,
                        w_nominal_tracking=1.0, 
                        init_t=False,
                        # Fewer iterations for speed (adjust based on CPU power)
                        n_iter=2
                    )
                    q_current = q_new
                except Exception as e:
                    print(f"Retargeting error: {e}")
                    # Continue loop, don't crash

                # 5. Update Viser
                # q_current is full 36-dim (7 base + 29 joints)
                retargeter.robot_base.position = q_current[0:3]
                retargeter.robot_base.wxyz = q_current[3:7]
                
                # Update actuated joints
                retargeter.viser_robot.update_cfg(q_current[7:])

                # Draw skeleton on frame
                mp_drawing.draw_landmarks(
                    frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=(0,0,255), thickness=2)
                )

            # FPS Display
            dt = time.time() - t0
            fps = 1.0 / max(dt, 1e-6)
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow("Live Retargeting", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("Exiting...")

if __name__ == "__main__":
    main()
