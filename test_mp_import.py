try:
    import mediapipe.python.solutions.pose as mp_pose

    print("Success: explicit import worked")
    print(f"Pose class available: {hasattr(mp_pose, 'Pose')}")
except ImportError as e:
    print(f"ImportError: {e}")
    try:
        import mediapipe as mp

        print(f"mp.solutions available: {hasattr(mp, 'solutions')}")
        if hasattr(mp, "solutions"):
            print(f"mp.solutions.pose available: {hasattr(mp.solutions, 'pose')}")
    except Exception as e2:
        print(f"Second attempt failed: {e2}")
