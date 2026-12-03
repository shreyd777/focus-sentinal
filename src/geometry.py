from dataclasses import dataclass
import math
from typing import Optional


@dataclass
class PostureMetrics:
    vertical_ratio: float      # Nose-to-mid-shoulder vertical distance / shoulder width
    shoulder_tilt_deg: float   # Angle of shoulder line in degrees
    head_offset_ratio: float   # Horizontal nose drift from shoulder center / shoulder width


class PostureAnalyzer:
    def __init__(self, ema_alpha: float = 0.25):
        self.alpha = ema_alpha
        self._smoothed: Optional[PostureMetrics] = None
        self.baseline: Optional[PostureMetrics] = None
        self._calib_buffer: list[PostureMetrics] = []
        self.is_calibrating: bool = False

    def start_calibration(self) -> None:
        self._calib_buffer.clear()
        self.is_calibrating = True

    def compute_raw(self, landmarks: list) -> Optional[PostureMetrics]:
        # MediaPipe 33-point pose topology:
        # 0 = Nose, 11 = Left Shoulder, 12 = Right Shoulder
        nose = landmarks[0]
        l_sh = landmarks[11]
        r_sh = landmarks[12]

        # Skip frame if upper-body landmarks have low visibility
        if min(nose.visibility, l_sh.visibility, r_sh.visibility) < 0.6:
            return None

        dx = r_sh.x - l_sh.x
        dy = r_sh.y - l_sh.y
        shoulder_width = math.hypot(dx, dy)
        if shoulder_width < 1e-4:
            return None

        mid_x = (l_sh.x + r_sh.x) / 2.0
        mid_y = (l_sh.y + r_sh.y) / 2.0

        # In image coords, Y increases downward, so upright nose has smaller Y than shoulders
        vertical_ratio = (mid_y - nose.y) / shoulder_width
        head_offset_ratio = abs(nose.x - mid_x) / shoulder_width

        # Normalize tilt angle around horizontal (0 deg = level shoulders)
        raw_angle = abs(math.degrees(math.atan2(dy, dx)))
        shoulder_tilt_deg = min(raw_angle, abs(180.0 - raw_angle))

        return PostureMetrics(
            vertical_ratio=vertical_ratio,
            shoulder_tilt_deg=shoulder_tilt_deg,
            head_offset_ratio=head_offset_ratio,
        )

    def update(self, landmarks: list) -> Optional[PostureMetrics]:
        raw = self.compute_raw(landmarks)
        if raw is None:
            return None

        if self._smoothed is None:
            self._smoothed = raw
        else:
            a = self.alpha
            self._smoothed = PostureMetrics(
                vertical_ratio=a * raw.vertical_ratio + (1 - a) * self._smoothed.vertical_ratio,
                shoulder_tilt_deg=a * raw.shoulder_tilt_deg + (1 - a) * self._smoothed.shoulder_tilt_deg,
                head_offset_ratio=a * raw.head_offset_ratio + (1 - a) * self._smoothed.head_offset_ratio,
            )

        if self.is_calibrating:
            self._calib_buffer.append(self._smoothed)
            if len(self._calib_buffer) >= 24:  # ~3 seconds at 8 FPS
                n = len(self._calib_buffer)
                self.baseline = PostureMetrics(
                    vertical_ratio=sum(m.vertical_ratio for m in self._calib_buffer) / n,
                    shoulder_tilt_deg=sum(m.shoulder_tilt_deg for m in self._calib_buffer) / n,
                    head_offset_ratio=sum(m.head_offset_ratio for m in self._calib_buffer) / n,
                )
                self.is_calibrating = False

        return self._smoothed

    def evaluate_state(self, metrics: PostureMetrics) -> tuple[str, str]:
        if self.is_calibrating:
            progress = int((len(self._calib_buffer) / 24) * 100)
            return "CALIBRATING", f"Sit upright... {progress}%"

        if self.baseline is None:
            return "UNCALIBRATED", "Press [C] while sitting straight"

        # Detect turtle-neck forward slouch (>18% drop in vertical nose-shoulder ratio)
        slouch_drop = (self.baseline.vertical_ratio - metrics.vertical_ratio) / self.baseline.vertical_ratio
        if slouch_drop > 0.18:
            return "SLOUCHING", f"Forward lean (-{slouch_drop * 100:.0f}%)"

        if metrics.shoulder_tilt_deg > 11.0:
            return "ASYMMETRIC", f"Shoulder tilt ({metrics.shoulder_tilt_deg:.1f} deg)"

        return "FOCUSED", "Posture locked in"