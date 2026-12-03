import time
import cv2
from src.geometry import PostureAnalyzer
from src.inference import EdgePoseDetector

STATE_COLORS = {
    "FOCUSED": (80, 220, 100),       # Green
    "CALIBRATING": (255, 200, 0),    # Cyan-yellow
    "UNCALIBRATED": (200, 200, 200), # Light gray
    "SLOUCHING": (60, 70, 255),      # Red
    "ASYMMETRIC": (0, 165, 255),     # Orange
    "AWAY": (140, 140, 140),         # Muted gray
}


def draw_hud(frame, landmarks, status: str, detail: str, metrics, fps: float) -> None:
    h, w, _ = frame.shape
    color = STATE_COLORS.get(status, (255, 255, 255))

    # Draw key posture skeleton points (Nose=0, L_Shoulder=11, R_Shoulder=12)
    if landmarks:
        pts = {}
        for idx in (0, 11, 12):
            lm = landmarks[idx]
            pts[idx] = (int(lm.x * w), int(lm.y * h))
            cv2.circle(frame, pts[idx], 6, color, -1)

        mid_shoulder = ((pts[11][0] + pts[12][0]) // 2, (pts[11][1] + pts[12][1]) // 2)
        cv2.line(frame, pts[11], pts[12], color, 2)
        cv2.line(frame, pts[0], mid_shoulder, (255, 255, 255), 2)

    # Top-left semi-transparent telemetry card
    overlay = frame.copy()
    cv2.rectangle(overlay, (14, 14), (370, 145), (20, 20, 24), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    cv2.putText(frame, f"STATUS: {status}", (26, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2)
    cv2.putText(frame, detail, (26, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 230, 230), 1)

    if metrics:
        telemetry = f"V-Ratio: {metrics.vertical_ratio:.2f} | Tilt: {metrics.shoulder_tilt_deg:.1f} deg"
        cv2.putText(frame, telemetry, (26, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)

    cv2.putText(frame, f"Edge Poll: {fps:.1f} FPS  |  [C] Calibrate  [Q] Quit", (26, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 0.43, (140, 200, 255), 1)


def main() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    detector = EdgePoseDetector()
    analyzer = PostureAnalyzer(ema_alpha=0.25)

    last_seen = time.monotonic()
    target_interval = 1.0 / 8.0  # 8 FPS active polling

    try:
        while True:
            loop_start = time.monotonic()
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)  # Mirror view
            landmarks = detector.detect(frame)

            if landmarks is not None:
                last_seen = time.monotonic()
                target_interval = 1.0 / 8.0
                metrics = analyzer.update(landmarks)
                if metrics:
                    status, detail = analyzer.evaluate_state(metrics)
                else:
                    status, detail = "LOW_CONF", "Adjust lighting or framing"
            else:
                metrics = None
                if time.monotonic() - last_seen > 8.0:
                    status, detail = "AWAY", "Idle power-save mode (1 FPS)"
                    target_interval = 1.0  # Drop to 1 FPS when away
                else:
                    status, detail = "SEARCHING", "No upper body detected"

            elapsed = time.monotonic() - loop_start
            sleep_time = max(0.0, target_interval - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)

            effective_fps = 1.0 / max(1e-4, time.monotonic() - loop_start)
            draw_hud(frame, landmarks, status, detail, metrics, effective_fps)
            cv2.imshow("Focus & Posture Sentinel (v0.1)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("c"):
                analyzer.start_calibration()

    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()