# AI Vision App: Gestures + Stroke Spill Warning

Real-time webcam app using Python, MediaPipe Hands, and OpenCV for:
- **Gesture recognition**: Pinch, Punch, Handshake (with TTS announcements)
- **Stroke patient spill warning**: Detects hand tilt > 20° and warns with beep + red message

## Setup

```bash
pip install -r requirements.txt
```

## Run

**Desktop (OpenCV window):**
```bash
python main.py
```
Press **q** to quit.

**Web (Flask + browser):**
```bash
python app.py
```
Open http://localhost:5000 in your browser.

## Sensitivity (config.py)

Adjust parameters in `config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `TILT_WARNING_THRESHOLD_DEGREES` | 20 | Degrees from horizontal before spill warning. Lower = more sensitive |
| `TILT_WARNING_COOLDOWN_SECONDS` | 1.5 | Seconds between beeps |
| `PINCH_DISTANCE_THRESHOLD` | 0.08 | Max thumb–index distance for pinch |
| `PUNCH_VELOCITY_THRESHOLD` | 0.015 | Z-velocity for punch detection |
| `HANDSHAKE_DISPLACEMENT_THRESHOLD` | 0.08 | Vertical movement for handshake |
| `GESTURE_TTS_COOLDOWN_SECONDS` | 2.0 | Seconds between TTS announcements |
| `BEEP_FREQUENCY_HZ` | 2000 | Spill beep frequency |
| `BEEP_DURATION_MS` | 300 | Spill beep duration |

## Structure

- `config.py` – All tunable thresholds
- `gesture_detector.py` – Pinch, Punch, Handshake logic
- `tilt_detector.py` – Wrist angle and spill warning
- `main.py` – Desktop mode (OpenCV window)
- `app.py` – Web mode (Flask MJPEG stream)
