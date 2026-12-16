from types import SimpleNamespace
from src.geometry import PostureAnalyzer


def make_landmarks(
    nose_y: float = 0.30,
    left_shoulder_y: float = 0.55,
    right_shoulder_y: float = 0.55,
    visibility: float = 0.99,
):
    # Build a 33-point synthetic MediaPipe Pose landmark list
    pts = [SimpleNamespace(x=0.50, y=0.50, visibility=visibility) for _ in range(33)]
    pts[0] = SimpleNamespace(x=0.50, y=nose_y, visibility=visibility)            # Nose
    pts[11] = SimpleNamespace(x=0.60, y=left_shoulder_y, visibility=visibility)  # Left shoulder
    pts[12] = SimpleNamespace(x=0.40, y=right_shoulder_y, visibility=visibility) # Right shoulder
    return pts


def calibrated_analyzer() -> PostureAnalyzer:
    analyzer = PostureAnalyzer(ema_alpha=1.0)
    analyzer.start_calibration()
    upright = make_landmarks()
    for _ in range(26):
        metrics = analyzer.update(upright)
        assert metrics is not None
    return analyzer


def test_uncalibrated_to_calibrating_transition():
    analyzer = PostureAnalyzer(ema_alpha=1.0)
    upright = make_landmarks()

    metrics = analyzer.update(upright)
    status, _ = analyzer.evaluate_state(metrics)
    assert status == "UNCALIBRATED"

    analyzer.start_calibration()
    metrics = analyzer.update(upright)
    status, _ = analyzer.evaluate_state(metrics)
    assert status == "CALIBRATING"


def test_upright_posture_registers_focused():
    analyzer = calibrated_analyzer()
    metrics = analyzer.update(make_landmarks())
    status, _ = analyzer.evaluate_state(metrics)
    assert status == "FOCUSED"


def test_forward_slouch_triggers_slouching():
    analyzer = calibrated_analyzer()
    # Drop nose close to shoulder line (simulating forward head/neck slouch)
    slouched = make_landmarks(nose_y=0.50)
    metrics = analyzer.update(slouched)
    status, _ = analyzer.evaluate_state(metrics)
    assert status == "SLOUCHING"


def test_uneven_shoulders_triggers_asymmetric():
    analyzer = calibrated_analyzer()
    # Tilt shoulder line sharply across dx=0.20
    tilted = make_landmarks(left_shoulder_y=0.51, right_shoulder_y=0.59)
    metrics = analyzer.update(tilted)
    status, _ = analyzer.evaluate_state(metrics)
    assert status == "ASYMMETRIC"


def test_low_visibility_landmarks_rejected():
    analyzer = PostureAnalyzer(ema_alpha=1.0)
    dark_frame = make_landmarks(visibility=0.10)
    assert analyzer.update(dark_frame) is None