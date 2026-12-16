import argparse
import time
import cv2
from src.benchmark import run_benchmark
from src.geometry import PostureAnalyzer
from src.inference import EdgePoseDetector
from src.notifier import DesktopNotifier
from src.state_machine import FocusStateMachine
from src.storage import TelemetryLogger

STATE_COLORS = {
    "FOCUSED": (80, 220, 100),       # Green
    "CALIBRATING": (255, 200, 0),    # Cyan-yellow
    "UNCALIBRATED": (200, 200, 200), # Light gray
    "DRIFTING": (0, 200, 255),       # Amber/yellow
    "ALERT": (50, 60, 255),          # Bright red
    "AWAY": (140, 140, 140),         # Muted gray
}


def draw_hud(frame, landmarks, status: str, detail: str, drift_progress: float, metrics, fps: float) -> None:
    h, w, _ = frame.shape
    color = STATE_COLORS.get(status, (255, 255, 255))

    if landmarks:
        pts = {}
        for idx in (0, 11, 12):
            lm = landmarks[idx]
            pts[idx] = (int(lm.x * w), int(lm.y * h))
            cv2.circle(frame, pts[idx], 6, color, -1)

        mid_shoulder = ((pts[11][0] + pts[12][0]) // 2, (pts[11][1] + pts[12][1]) // 2)
        cv2.line(frame, pts[11], pts[12], color, 2)
        cv2.line(frame, pts[0], mid_shoulder, (255, 255, 255), 2)

    overlay = frame.copy()
    cv2.rectangle(overlay, (14, 14), (385, 155), (20, 20, 24), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    cv2.putText(frame, f"STATUS: {status}", (26, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2)
    cv2.putText(frame, detail, (26, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (230, 230, 230), 1)

    if drift_progress > 0.0:
        bar_x, bar_y, bar_w, bar_h = 26, 82, 340, 8
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 70), -1)
        fill_w = int(bar_w * drift_progress)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), color, -1)

    if metrics:
        telemetry = f"V-Ratio: {metrics.vertical_ratio:.2f} | Tilt: {metrics.shoulder_tilt_deg:.1f} deg"
        cv2.putText(frame, telemetry, (26, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)

    cv2.putText(frame, f"Edge Poll: {fps:.1f} FPS  |  [C] Calibrate  [Q] Quit", (26, 142),
                cv2.FONT_HERSHEY_SIMPLEX, 0.43, (140, 200, 255), 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Edge-CV Focus & Posture Sentinel")
    parser.add_argument("--headless", action="store_true", help="Run silently in background without webcam window")
    parser.add_argument("--grace", type=float, default=8.0, help="Grace period in seconds before triggering alert")
    parser.add_argument("--cooldown", type=float, default=30.0, help="Cooldown in seconds between notifications")
    parser.add_argument("--benchmark", action="store_true", help="Profile 100 frames of edge latency, CPU, and RAM")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.benchmark:
        run_benchmark(num_frames=100)
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    detector = EdgePoseDetector()
    analyzer = PostureAnalyzer(ema_alpha=0.25)
    fsm = FocusStateMachine(grace_period_sec=args.grace, alert_cooldown_sec=args.cooldown)
    notifier = DesktopNotifier()
    logger = TelemetryLogger(mode="headless" if args.headless else "hud")

    if args.headless:
        print(f"[Sentinel] Session {logger.session_id} started in HEADLESS mode (Ctrl+C to stop).")
        print("[Sentinel] Sit upright — auto-calibrating baseline now...")
        analyzer.start_calibration()

    last_seen = time.monotonic()
    last_printed_status = ""
    target_interval = 1.0 / 8.0

    try:
        while True:
            loop_start = time.monotonic()
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            landmarks = detector.detect(frame)
            drift_progress = 0.0

            if landmarks is not None:
                last_seen = time.monotonic()
                target_interval = 1.0 / 8.0
                metrics = analyzer.update(landmarks)
                if metrics:
                    raw_status, raw_detail = analyzer.evaluate_state(metrics)
                    state = fsm.update(raw_status, raw_detail)
                    status, detail, drift_progress = state.status, state.detail, state.drift_progress
                    if state.should_notify:
                        notifier.send_alert(state.alert_title, state.alert_message)
                else:
                    fsm.reset_drift()
                    status, detail = "LOW_CONF", "Adjust lighting or framing"
            else:
                metrics = None
                fsm.reset_drift()
                if time.monotonic() - last_seen > 8.0:
                    status, detail = "AWAY", "Idle power-save mode (1 FPS)"
                    target_interval = 1.0
                else:
                    status, detail = "SEARCHING", "No upper body detected"

            logger.record(status, metrics)

            if args.headless and status != last_printed_status:
                print(f"[Sentinel] {status}: {detail}")
                last_printed_status = status

            elapsed = time.monotonic() - loop_start
            sleep_time = max(0.0, target_interval - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)

            if not args.headless:
                effective_fps = 1.0 / max(1e-4, time.monotonic() - loop_start)
                draw_hud(frame, landmarks, status, detail, drift_progress, metrics, effective_fps)
                cv2.imshow("Focus & Posture Sentinel (v1.0)", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("c"):
                    analyzer.start_calibration()

    except KeyboardInterrupt:
        print("\n[Sentinel] Shutting down cleanly...")
    finally:
        logger.close()
        cap.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()