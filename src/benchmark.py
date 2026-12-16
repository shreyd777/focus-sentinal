import os
import time
import cv2
import numpy as np
import psutil
from src.geometry import PostureAnalyzer
from src.inference import EdgePoseDetector
from src.state_machine import FocusStateMachine


def run_benchmark(num_frames: int = 100) -> None:
    print(f"[Benchmark] Profiling edge pipeline across {num_frames} frames...")
    process = psutil.Process(os.getpid())
    # Discard initial 0.0 reading per psutil CPU measurement behavior
    process.cpu_percent(interval=None)

    detector = EdgePoseDetector()
    analyzer = PostureAnalyzer(ema_alpha=0.25)
    fsm = FocusStateMachine()

    cap = cv2.VideoCapture(0)
    use_webcam = cap.isOpened()
    synthetic_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Warm up model weights before timing
    warmup = cap.read()[1] if use_webcam else synthetic_frame
    detector.detect(warmup)

    latencies_ms = []
    start_wall = time.perf_counter()

    try:
        for _ in range(num_frames):
            if use_webcam:
                ret, frame = cap.read()
                if not ret:
                    frame = synthetic_frame
            else:
                frame = synthetic_frame

            t0 = time.perf_counter()
            landmarks = detector.detect(frame)
            if landmarks is not None:
                metrics = analyzer.update(landmarks)
                if metrics:
                    raw_status, raw_detail = analyzer.evaluate_state(metrics)
                    fsm.update(raw_status, raw_detail)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)
    finally:
        if use_webcam:
            cap.release()
        detector.close()

    total_sec = time.perf_counter() - start_wall
    cpu_pct = process.cpu_percent(interval=None)
    ram_mb = process.memory_info().rss / (1024 * 1024)

    avg_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    max_fps = 1000.0 / max(1e-3, avg_ms)

    print("\n=== Edge-CV Sentinel Benchmark Results ===")
    print(f"Input Source      : {'Live Webcam (640x480)' if use_webcam else 'Synthetic Frame (640x480)'}")
    print(f"Mean Latency      : {avg_ms:.2f} ms / frame")
    print(f"P95 Latency       : {p95_ms:.2f} ms / frame")
    print(f"Max Throughput    : {max_fps:.1f} FPS (throttled to 8.0 FPS in active use)")
    print(f"Process RAM (RSS) : {ram_mb:.1f} MB")
    print(f"Process CPU Load  : {cpu_pct:.1f}% (total wall time: {total_sec:.2f}s)")
    print("==========================================\n")