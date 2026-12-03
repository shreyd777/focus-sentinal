from pathlib import Path
import time
import urllib.request
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)


class EdgePoseDetector:
    def __init__(self, model_path: str = "models/pose_landmarker_lite.task"):
        path = Path(model_path)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            print(f"[Sentinel] Downloading lightweight pose model to {path}...")
            urllib.request.urlretrieve(MODEL_URL, path)

        base_options = python.BaseOptions(model_asset_path=str(path))
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)

    def detect(self, bgr_frame: np.ndarray):
        rgb_frame = np.ascontiguousarray(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int(time.monotonic() * 1000)
        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        if result.pose_landmarks:
            return result.pose_landmarks[0]
        return None

    def close(self) -> None:
        self.landmarker.close()