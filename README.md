# Focus & Posture Sentinel

A lightweight, privacy-first edge computer vision utility that tracks desk posture and focus state in real time. Runs 100% locally on CPU—zero video frames ever touch the cloud.

---

### How It Works (`v0.1`)

* **3-Second Baseline Calibration (`[C]`):** Captures your neutral upright shoulder width and neck height over 24 frames, normalizing all future measurements as relative ratios so camera angle and chair distance don't break detection.
* **Biomechanical Signals:** Tracks vertical nose-to-shoulder ratio (catching forward "turtle-neck" slouching) and shoulder line tilt angle (catching uneven leaning).
* **Temporal Smoothing:** Filters raw landmark jitter using an Exponential Moving Average ($\alpha = 0.25$) to prevent single-frame false positives.
* **Adaptive Edge Polling:** Caps active inference at **8 FPS** to keep CPU overhead minimal, automatically throttling down to **1 FPS** power-save mode when you step away from your desk.

---

### Project Structure

```text
focus-sentinal/
├── src/
│   ├── geometry.py      # Normalized posture ratios, EMA filter & calibration logic
│   └── inference.py     # MediaPipe PoseLandmarker wrapper & auto model fetcher
├── main.py              # Adaptive webcam capture loop & OpenCV telemetry HUD
└── .gitignore
```

---

### Quickstart

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/shreyd777/focus-sentinal.git](https://github.com/shreyd777/focus-sentinal.git)
   cd focus-sentinal
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv venv
   venv\Scripts\activate
   pip install mediapipe opencv-python numpy
   ```

3. **Run the sentinel:**
   ```bash
   python main.py
   ```
   *(The lightweight float16 MediaPipe pose model auto-downloads into `models/` on first launch.)*

#### Controls
* **`C`** — Sit upright and press `C` to run the 3-second baseline calibration.
* **`Q`** — Quit the application cleanly.

---

### Development Roadmap

* [x] **`v0.1` — Core Vision & Telemetry HUD:** Real-time landmark extraction, 3-second calibration, EMA smoothing, and adaptive 8 FPS / 1 FPS polling.
* [ ] **`v0.2` — Smart Hysteresis & Alerts:** Add an 8-second grace-period timer to eliminate brief false alarms, native Windows desktop toast notifications, and a background `--headless` flag.
* [ ] **`v0.3` — Telemetry Storage & Analytics:** Log session events to SQLite and build a local Streamlit dashboard tracking daily focus streaks and slump hours.
* [ ] **`v1.0` — Benchmarks & Test Suite:** Add `pytest` unit tests for coordinate geometry, profile CPU/RAM footprint, and add a live demo capture.