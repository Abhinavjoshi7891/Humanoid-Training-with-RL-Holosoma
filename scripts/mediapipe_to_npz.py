#!/usr/bin/env python3
"""
MediaPipe Pose → SAM3D NPZ converter.

Accepts an MP4 video file or live webcam feed, runs MediaPipe Pose estimation,
maps the 33 landmarks to the 127-joint SAM3D format, and saves as NPZ compatible
with the holosoma retargeting pipeline.

Usage:
    # From a video file:
    python scripts/mediapipe_to_npz.py --source path/to/video.mp4

    # From webcam (device 0):
    python scripts/mediapipe_to_npz.py --source 0

    # Custom output path:
    python scripts/mediapipe_to_npz.py --source video.mp4 --output demo_data/sam3d/my_motion.npz
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import mediapipe as mp
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# MediaPipe landmark indices (from mediapipe.solutions.pose)
# ─────────────────────────────────────────────────────────────────────────────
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
MP_LEFT_HEEL = 29
MP_RIGHT_HEEL = 30
MP_LEFT_FOOT_INDEX = 31
MP_RIGHT_FOOT_INDEX = 32

# ─────────────────────────────────────────────────────────────────────────────
# SAM3D joint indices (from data_type.py SAM3D_DEMO_JOINTS, 127 joints)
# Only the 15 joints used by the (sam3d, g1) retargeting mapping matter:
#   root(0), l_upleg(1), l_lowleg(2), l_foot(3), l_ball(7),
#   r_upleg(18), r_lowleg(19), r_foot(20), r_ball(23),
#   c_spine0(35→idx 35 if full list), l_uparm, l_lowarm, l_wrist,
#   r_uparm, r_lowarm, r_wrist
# We also populate a few spine/neck joints for interpolation.
# ─────────────────────────────────────────────────────────────────────────────

# Full SAM3D joint name → index (from data_type.py SAM3D_DEMO_JOINTS)
SAM3D_JOINT_NAMES = [
    "root",                     # 0
    "l_upleg",                  # 1
    "l_lowleg",                 # 2
    "l_foot",                   # 3
    "l_talocrural",             # 4
    "l_subtalar",               # 5
    "l_transversetarsal",       # 6
    "l_ball",                   # 7
    "l_lowleg_twist1_proc",     # 8
    "l_lowleg_twist2_proc",     # 9
    "l_lowleg_twist3_proc",     # 10
    "l_lowleg_twist4_proc",     # 11
    "l_upleg_twist0_proc",      # 12
    "l_upleg_twist1_proc",      # 13
    "l_upleg_twist2_proc",      # 14
    "l_upleg_twist3_proc",      # 15
    "l_upleg_twist4_proc",      # 16
    "r_upleg",                  # 17  (NOTE: SAM3D uses index 17 not 18!)
    "r_lowleg",                 # 18
    "r_foot",                   # 19
    "r_talocrural",             # 20
    "r_subtalar",               # 21
    "r_transversetarsal",       # 22
    "r_ball",                   # 23
    "r_lowleg_twist1_proc",     # 24
    "r_lowleg_twist2_proc",     # 25
    "r_lowleg_twist3_proc",     # 26
    "r_lowleg_twist4_proc",     # 27
    "r_upleg_twist0_proc",      # 28
    "r_upleg_twist1_proc",      # 29
    "r_upleg_twist2_proc",      # 30
    "r_upleg_twist3_proc",      # 31
    "r_upleg_twist4_proc",      # 32
    "c_spine0",                 # 33
    "c_spine1",                 # 34
    "c_spine2",                 # 35
    "c_spine3",                 # 36
    "r_clavicle",               # 37
    "r_uparm",                  # 38
    "r_lowarm",                 # 39
    "r_wrist_twist",            # 40
    "r_wrist",                  # 41
    # ... finger joints 42-62
]

# Build SAM3D name→index map from the actual list
_SAM3D_IDX = {}
# We add src to path so we can import the actual list
_src_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src", "holosoma_retargeting", "holosoma_retargeting"))
if os.path.isdir(_src_root):
    sys.path.insert(0, _src_root)
    try:
        from config_types.data_type import SAM3D_DEMO_JOINTS  # noqa: E402
        _SAM3D_IDX = {name: i for i, name in enumerate(SAM3D_DEMO_JOINTS)}
        NUM_SAM3D_JOINTS = len(SAM3D_DEMO_JOINTS)
    except ImportError:
        NUM_SAM3D_JOINTS = 126
else:
    NUM_SAM3D_JOINTS = 126

# Fallback indices if import fails
SAM3D = {
    "root": _SAM3D_IDX.get("root", 0),
    "l_upleg": _SAM3D_IDX.get("l_upleg", 1),
    "l_lowleg": _SAM3D_IDX.get("l_lowleg", 2),
    "l_foot": _SAM3D_IDX.get("l_foot", 3),
    "l_talocrural": _SAM3D_IDX.get("l_talocrural", 4),
    "l_subtalar": _SAM3D_IDX.get("l_subtalar", 5),
    "l_transversetarsal": _SAM3D_IDX.get("l_transversetarsal", 6),
    "l_ball": _SAM3D_IDX.get("l_ball", 7),
    "r_upleg": _SAM3D_IDX.get("r_upleg", 17),
    "r_lowleg": _SAM3D_IDX.get("r_lowleg", 18),
    "r_foot": _SAM3D_IDX.get("r_foot", 19),
    "r_talocrural": _SAM3D_IDX.get("r_talocrural", 20),
    "r_subtalar": _SAM3D_IDX.get("r_subtalar", 21),
    "r_transversetarsal": _SAM3D_IDX.get("r_transversetarsal", 22),
    "r_ball": _SAM3D_IDX.get("r_ball", 23),
    "c_spine0": _SAM3D_IDX.get("c_spine0", 33),
    "c_spine1": _SAM3D_IDX.get("c_spine1", 34),
    "c_spine2": _SAM3D_IDX.get("c_spine2", 35),
    "c_spine3": _SAM3D_IDX.get("c_spine3", 36),
    "r_clavicle": _SAM3D_IDX.get("r_clavicle", 37),
    "r_uparm": _SAM3D_IDX.get("r_uparm", 38),
    "r_lowarm": _SAM3D_IDX.get("r_lowarm", 39),
    "r_wrist": _SAM3D_IDX.get("r_wrist", 41),
    "l_clavicle": _SAM3D_IDX.get("l_clavicle", 73),
    "l_uparm": _SAM3D_IDX.get("l_uparm", 74),
    "l_lowarm": _SAM3D_IDX.get("l_lowarm", 75),
    "l_wrist": _SAM3D_IDX.get("l_wrist", 77),
    "c_neck": _SAM3D_IDX.get("c_neck", 109),
    "c_head": _SAM3D_IDX.get("c_head", 112),
}


def landmarks_to_world(landmarks, frame_width, frame_height, depth_scale=1.0):
    """
    Convert MediaPipe Pose landmarks to world-space 3D coordinates.

    MediaPipe gives:
      - x, y: normalized image coordinates [0, 1]
      - z: depth relative to hip midpoint (in same units as x, roughly)
      - visibility: confidence score

    We convert to metric coordinates using a heuristic:
      - Use the torso length (shoulder-to-hip) as a scale reference (~0.5m)
      - X/Y from normalized image coords scaled by torso reference
      - Z from MediaPipe depth

    Returns: (33, 3) array in camera frame [X-right, Y-down, Z-forward]
    """
    pts = np.zeros((33, 3))
    for i, lm in enumerate(landmarks):
        pts[i, 0] = lm.x * frame_width   # pixels
        pts[i, 1] = lm.y * frame_height   # pixels
        pts[i, 2] = lm.z * frame_width    # MediaPipe z is relative depth, scaled like x

    # Convert from pixels to approximate meters using torso as reference
    # Average torso length (shoulder midpoint to hip midpoint) ≈ 0.45m
    shoulder_mid = (pts[MP_LEFT_SHOULDER] + pts[MP_RIGHT_SHOULDER]) / 2.0
    hip_mid = (pts[MP_LEFT_HIP] + pts[MP_RIGHT_HIP]) / 2.0
    torso_length_px = np.linalg.norm(shoulder_mid - hip_mid)

    if torso_length_px < 1.0:
        torso_length_px = 200.0  # fallback

    REAL_TORSO_M = 0.45
    scale = REAL_TORSO_M / torso_length_px

    pts *= scale * depth_scale

    return pts


def mediapipe_to_sam3d(mp_pts):
    """
    Map 33 MediaPipe landmarks to 127 SAM3D joint positions.

    MediaPipe frame: X-right, Y-down, Z-forward (camera frame)
    Robot frame: X-forward, Y-left, Z-up

    Coordinate transform: [mp_x, mp_y, mp_z] → [mp_z, -mp_x, -mp_y]
    """
    sam3d = np.zeros((NUM_SAM3D_JOINTS, 3))

    # ── Direct mappings ──────────────────────────────────────────────────
    direct_map = {
        SAM3D["l_upleg"]: MP_LEFT_HIP,
        SAM3D["l_lowleg"]: MP_LEFT_KNEE,
        SAM3D["l_foot"]: MP_LEFT_ANKLE,
        SAM3D["l_ball"]: MP_LEFT_FOOT_INDEX,

        SAM3D["r_upleg"]: MP_RIGHT_HIP,
        SAM3D["r_lowleg"]: MP_RIGHT_KNEE,
        SAM3D["r_foot"]: MP_RIGHT_ANKLE,
        SAM3D["r_ball"]: MP_RIGHT_FOOT_INDEX,

        SAM3D["l_uparm"]: MP_LEFT_SHOULDER,
        SAM3D["l_lowarm"]: MP_LEFT_ELBOW,
        SAM3D["l_wrist"]: MP_LEFT_WRIST,

        SAM3D["r_uparm"]: MP_RIGHT_SHOULDER,
        SAM3D["r_lowarm"]: MP_RIGHT_ELBOW,
        SAM3D["r_wrist"]: MP_RIGHT_WRIST,

        SAM3D["c_head"]: MP_NOSE,
    }

    for sam_idx, mp_idx in direct_map.items():
        sam3d[sam_idx] = mp_pts[mp_idx]

    # ── Synthesized joints ───────────────────────────────────────────────
    # Root = hip midpoint
    hip_mid = (mp_pts[MP_LEFT_HIP] + mp_pts[MP_RIGHT_HIP]) / 2.0
    sam3d[SAM3D["root"]] = hip_mid

    # Foot sub-joints: interpolate between ankle and ball
    for side in ["l", "r"]:
        ankle = sam3d[SAM3D[f"{side}_foot"]]
        ball = sam3d[SAM3D[f"{side}_ball"]]
        heel_mp = mp_pts[MP_LEFT_HEEL if side == "l" else MP_RIGHT_HEEL]
        sam3d[SAM3D[f"{side}_talocrural"]] = 0.7 * ankle + 0.3 * ball
        sam3d[SAM3D[f"{side}_subtalar"]] = 0.5 * ankle + 0.5 * ball
        sam3d[SAM3D[f"{side}_transversetarsal"]] = 0.3 * ankle + 0.7 * ball

    # Spine chain: interpolate between hip_mid and shoulder_mid
    shoulder_mid = (mp_pts[MP_LEFT_SHOULDER] + mp_pts[MP_RIGHT_SHOULDER]) / 2.0
    for i, key in enumerate(["c_spine0", "c_spine1", "c_spine2", "c_spine3"]):
        t = (i + 1) / 5.0  # 0.2, 0.4, 0.6, 0.8
        sam3d[SAM3D[key]] = hip_mid + t * (shoulder_mid - hip_mid)

    # Neck: slightly above shoulder midpoint
    sam3d[SAM3D["c_neck"]] = shoulder_mid + 0.3 * (shoulder_mid - hip_mid)

    # Clavicles: shoulder positions
    sam3d[SAM3D["l_clavicle"]] = 0.7 * shoulder_mid + 0.3 * mp_pts[MP_LEFT_SHOULDER]
    sam3d[SAM3D["r_clavicle"]] = 0.7 * shoulder_mid + 0.3 * mp_pts[MP_RIGHT_SHOULDER]

    # ── Twist/proc joints: interpolate along bone ────────────────────────
    # These are sub-joints between parent joints, used for smooth deformation
    # They don't affect the retargeting mapping but prevent NaN issues
    _interpolate_twist_joints(sam3d)

    # ── Coordinate transform: Camera → Robot ─────────────────────────────
    # [x, y, z] → [z, -x, -y]
    transformed = np.zeros_like(sam3d)
    transformed[:, 0] = sam3d[:, 2]    # X_robot = Z_camera (forward)
    transformed[:, 1] = -sam3d[:, 0]   # Y_robot = -X_camera (left)
    transformed[:, 2] = -sam3d[:, 1]   # Z_robot = -Y_camera (up)

    return transformed


def _interpolate_twist_joints(sam3d):
    """Fill in twist/proc joints by interpolating between parent and child."""
    # Left leg twists
    _fill_twist(sam3d, SAM3D["l_lowleg"], SAM3D["l_foot"], 8, 4)   # l_lowleg_twist 1-4
    _fill_twist(sam3d, SAM3D["l_upleg"], SAM3D["l_lowleg"], 12, 5)  # l_upleg_twist 0-4

    # Right leg twists
    _fill_twist(sam3d, SAM3D["r_lowleg"], SAM3D["r_foot"], 24, 4)  # r_lowleg_twist 1-4
    _fill_twist(sam3d, SAM3D["r_upleg"], SAM3D["r_lowleg"], 28, 5)  # r_upleg_twist 0-4

    # Arm twists (if indices exist)
    if "r_lowarm" in SAM3D and "r_wrist" in SAM3D:
        r_lowarm_twist_start = _SAM3D_IDX.get("r_lowarm_twist1_proc", 64)
        _fill_twist(sam3d, SAM3D["r_lowarm"], SAM3D["r_wrist"], r_lowarm_twist_start, 4)
        r_uparm_twist_start = _SAM3D_IDX.get("r_uparm_twist0_proc", 68)
        _fill_twist(sam3d, SAM3D["r_uparm"], SAM3D["r_lowarm"], r_uparm_twist_start, 5)

    if "l_lowarm" in SAM3D and "l_wrist" in SAM3D:
        l_lowarm_twist_start = _SAM3D_IDX.get("l_lowarm_twist1_proc", 100)
        _fill_twist(sam3d, SAM3D["l_lowarm"], SAM3D["l_wrist"], l_lowarm_twist_start, 4)
        l_uparm_twist_start = _SAM3D_IDX.get("l_uparm_twist0_proc", 104)
        _fill_twist(sam3d, SAM3D["l_uparm"], SAM3D["l_lowarm"], l_uparm_twist_start, 5)


def _fill_twist(sam3d, parent_idx, child_idx, start_idx, count):
    """Interpolate `count` twist joints between parent and child."""
    parent = sam3d[parent_idx]
    child = sam3d[child_idx]
    for i in range(count):
        t = (i + 1) / (count + 1)
        idx = start_idx + i
        if idx < len(sam3d):
            sam3d[idx] = parent + t * (child - parent)


def process_video(source, output_path, show_preview=True, max_frames=None):
    """
    Process video/webcam source and extract poses.

    Args:
        source: Path to MP4 file, or integer for webcam device index
        output_path: Path to save the NPZ file
        show_preview: Whether to show a live preview window
        max_frames: Maximum number of frames to process (None = all)
    """
    # Determine input source
    if isinstance(source, int) or source.isdigit():
        cap = cv2.VideoCapture(int(source))
        source_name = f"webcam:{source}"
        is_live = True
    else:
        if not os.path.exists(source):
            print(f"Error: Video file not found: {source}")
            sys.exit(1)
        cap = cv2.VideoCapture(source)
        source_name = os.path.basename(source)
        is_live = False

    if not cap.isOpened():
        print(f"Error: Could not open video source: {source}")
        sys.exit(1)

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_live else 0

    print(f"Source: {source_name}")
    print(f"Resolution: {frame_width}x{frame_height}")
    print(f"FPS: {fps:.1f}")
    if total_frames_vid > 0:
        print(f"Total frames: {total_frames_vid}")
    print()

    # Initialize MediaPipe Pose
    # Robust import for different MediaPipe versions/installs
    try:
        import mediapipe.python.solutions.pose as mp_pose_module
        import mediapipe.python.solutions.drawing_utils as mp_drawing_module
        mp_pose = mp_pose_module
        mp_drawing = mp_drawing_module
    except ImportError:
        try:
            mp_pose = mp.solutions.pose
            mp_drawing = mp.solutions.drawing_utils
        except AttributeError:
            # Fallback for some windows/linux envs
            import mediapipe.solutions.pose as mp_pose
            import mediapipe.solutions.drawing_utils as mp_drawing

    all_frames = []
    frame_count = 0

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,        # Use the best model
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:
        print("Processing... (press 'q' to stop early)")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                if is_live:
                    continue
                break

            if max_frames and frame_count >= max_frames:
                break

            # Convert BGR to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb_frame)

            if results.pose_landmarks:
                # Convert landmarks to world coordinates
                mp_pts = landmarks_to_world(
                    results.pose_landmarks.landmark,
                    frame_width,
                    frame_height,
                )

                # Map to SAM3D format
                sam3d_pts = mediapipe_to_sam3d(mp_pts)
                all_frames.append(sam3d_pts)

                # Draw preview
                if show_preview:
                    mp_drawing.draw_landmarks(
                        frame,
                        results.pose_landmarks,
                        mp_pose.POSE_CONNECTIONS,
                        mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                        mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2),
                    )
            else:
                # No detection - repeat last frame or skip
                if all_frames:
                    all_frames.append(all_frames[-1].copy())

            frame_count += 1

            # Show preview
            if show_preview:
                status = f"Frame: {frame_count}"
                if total_frames_vid > 0:
                    pct = frame_count / total_frames_vid * 100
                    status += f" / {total_frames_vid} ({pct:.0f}%)"
                status += f" | Poses: {len(all_frames)}"
                cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 0), 2)

                cv2.imshow("MediaPipe Pose → Robot", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    print("\nStopped by user.")
                    break

            # Progress for video files
            if not is_live and frame_count % 100 == 0:
                print(f"  Processed {frame_count}/{total_frames_vid} frames...")

    cap.release()
    if show_preview:
        cv2.destroyAllWindows()

    if not all_frames:
        print("Error: No poses detected!")
        sys.exit(1)

    # Stack all frames
    global_positions = np.stack(all_frames, axis=0)  # (T, 127, 3)
    print(f"\nExtracted {global_positions.shape[0]} frames with {global_positions.shape[1]} joints")

    # Estimate height from skeleton
    # Use the distance from ankle to head across frames
    head_idx = SAM3D["c_head"]
    ankle_idx = SAM3D["l_foot"]
    heights = np.abs(global_positions[:, head_idx, 2] - global_positions[:, ankle_idx, 2])
    height = float(np.median(heights)) * 1.05  # Add 5% for top of head
    height = max(height, 1.4)  # minimum reasonable height
    height = min(height, 2.2)  # maximum reasonable height
    print(f"Estimated height: {height:.2f} m")

    # Verify root position
    root_z_mean = np.mean(global_positions[:, SAM3D["root"], 2])
    print(f"Root (pelvis) mean Z: {root_z_mean:.3f} m")

    # Save NPZ
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    np.savez(output_path, global_joint_positions=global_positions, height=height)
    print(f"\nSaved NPZ to: {output_path}")
    print(f"  Shape: {global_positions.shape}")
    print(f"  Height: {height:.2f} m")

    # Print retargeting command
    data_dir = os.path.dirname(os.path.abspath(output_path))
    task_name = os.path.splitext(os.path.basename(output_path))[0]
    print(f"""
╔══════════════════════════════════════════════════════════════╗
║  To retarget this motion to the G1 robot, run:              ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  python src/holosoma_retargeting/holosoma_retargeting/       ║
║    examples/robot_retarget.py \\                              ║
║    --data_path {data_dir} \\
║    --task-type robot_only \\                                  ║
║    --task-name {task_name} \\
║    --data_format sam3d \\                                     ║
║    --robot-config.robot-urdf-file \\                          ║
║      src/holosoma_retargeting/holosoma_retargeting/          ║
║      models/g1/g1_29dof.urdf \\                               ║
║    --retargeter.visualize                                    ║
╚══════════════════════════════════════════════════════════════╝
""")


def main():
    parser = argparse.ArgumentParser(
        description="Convert video/webcam poses (MediaPipe) to SAM3D NPZ format for robot retargeting",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a video file:
  python scripts/mediapipe_to_npz.py --source video.mp4

  # Use webcam (device 0):
  python scripts/mediapipe_to_npz.py --source 0

  # Limit to 300 frames, no preview:
  python scripts/mediapipe_to_npz.py --source video.mp4 --max-frames 300 --no-preview
        """,
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Video file path (MP4, AVI, etc.) or webcam device index (0, 1, ...)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output NPZ path (default: auto-generated from source name in demo_data/sam3d/)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum number of frames to process",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Disable live preview window",
    )

    args = parser.parse_args()

    # Auto-generate output path
    if args.output is None:
        if args.source.isdigit():
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            basename = f"webcam_{timestamp}"
        else:
            basename = os.path.splitext(os.path.basename(args.source))[0]
        args.output = f"src/holosoma_retargeting/holosoma_retargeting/demo_data/sam3d/{basename}.npz"

    process_video(
        source=args.source,
        output_path=args.output,
        show_preview=not args.no_preview,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
