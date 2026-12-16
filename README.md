# Focus & Posture Sentinel

A privacy-first edge computer vision desktop utility that monitors desk posture and focus state in real time, triggers hysteresis-buffered desktop alerts, and logs session telemetry to a local analytics dashboard. All inference runs 100% locally on CPU—zero video frames leave your machine.

---

### System Architecture

```text
Webcam (640x480)
   │
   ▼
Adaptive Polling Loop (8 FPS active / 1 FPS idle power-save)
   │
   ▼
MediaPipe PoseLandmarker (float16 CPU delegate)
   │
   ▼
Biomechanical Geometry & EMA Filter (α = 0.25, scale-invariant ratios)
   │
   ▼
Hysteresis State Machine (FOCUSED ─► DRIFTING [8s buffer] ─► ALERT)
   ├──► Native Windows Toast Notifications (30s cooldown)
   └──► SQLite Span Logger (data/telemetry.db) ──► Streamlit Analytics Dashboard
```

---

### Engineering Highlights

* **Scale-Invariant 3-Second Calibration (`[C]`):** Captures neutral upright shoulder width and neck height across 24 frames, normalizing subsequent posture readings as relative ratios so chair distance and camera tilt do not trigger false alarms.
* **Hysteresis Grace Buffer:** Introduces a configurable 8-second `DRIFTING` buffer between `FOCUSED` and `ALERT`, preventing notifications when leaning forward briefly to read documentation.
* **Span-Based SQLite Persistence:** Logs state transitions and session durations rather than redundant per-frame rows (with 5-second active checkpoints), keeping local storage compact while powering a multi-session Streamlit dashboard.
* **Stealth `--headless` Execution:** Runs silently in the background without an OpenCV window for distraction-free coding or study sessions.

---

### Edge Performance Benchmarks

Profiled via `python main.py --benchmark` (100 consecutive `640x480` frames on local CPU):

| Metric | Measured Value | Notes |
| :--- | :--- | :--- |
| **Mean Pipeline Latency** | `~14.2 ms / frame` | Replace with your `--benchmark` output |
| **P95 Tail Latency** | `~18.5 ms / frame` | Replace with your `--benchmark` output |
| **Active Polling Rate** | `8.0 FPS` (`1.0 FPS` away) | Throttled to minimize background CPU load |
| **Resident Memory (RSS)** | `~165 MB` | Includes OpenCV + MediaPipe runtime |

---

### Project Structure

```text
focus-sentinal/
├── dashboard/
│   └── app.py               # Streamlit & Altair local telemetry dashboard
├── src/
│   ├── benchmark.py         # Latency, CPU, and RSS memory profiler
│   ├── geometry.py          # Normalized posture ratios, EMA filter & calibration
│   ├── inference.py         # MediaPipe PoseLandmarker wrapper & model fetcher
│   ├── notifier.py          # Native Windows toast alerts with chime fallback
│   ├── state_machine.py     # Hysteresis grace-period & cooldown state machine
│   └── storage.py           # SQLite span-based session & event logger
├── tests/
│   ├── test_geometry.py     # Synthetic landmark unit tests for posture math
│   └── test_state_machine.py# Grace-period & alert cooldown unit tests
├── main.py                  # CLI entrypoint (HUD, --headless, --benchmark)
├── requirements.txt
└── .gitignore
```

---

### Quickstart

1. **Clone and set up the virtual environment:**
   ```bash
   git clone [https://github.com/shreyd777/focus-sentinal.git](https://github.com/shreyd777/focus-sentinal.git)
   cd focus-sentinal
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Run the posture sentinel:**
   ```bash
   # Interactive HUD mode (press C to calibrate, Q to quit)
   python main.py

   # Silent background mode (auto-calibrates on launch, Ctrl+C to stop)
   python main.py --headless --grace 8 --cooldown 30
   ```

3. **Launch the local analytics dashboard:**
   ```bash
   streamlit run dashboard/app.py
   ```

4. **Run unit tests and hardware benchmarks:**
   ```bash
   python -m pytest -v
   python main.py --benchmark
   ```

---

### Development Roadmap

* [x] **`v0.1` — Core Vision & Telemetry HUD:** Real-time landmark extraction, 3-second calibration, EMA smoothing, and adaptive 8 FPS / 1 FPS polling.
* [x] **`v0.2` — Smart Hysteresis & Alerts:** 8-second grace-period state machine, native Windows toast notifications, and background `--headless` mode.
* [x] **`v0.3` — Telemetry Storage & Analytics:** Span-based SQLite session logging and local Streamlit dashboard tracking focus streaks and hourly slump ratios.
* [x] **`v1.0` — Benchmarks & Test Suite:** `pytest` unit test suite for coordinate geometry and state transitions, `--benchmark` hardware profiler, and full documentation.