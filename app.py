"""
Flask web app: AI Vision streamed to browser via MJPEG.
Right hand only. SAFE 85°–115°. Spill after 5+ consecutive breach frames.
"""

import io
import threading
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, render_template_string

from mediapipe.tasks.python.core import base_options
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision.core import image as mp_image
from mediapipe.tasks.python.vision import hand_landmarker
from mediapipe.tasks.python.vision import drawing_utils as mp_drawing

import config
from gesture_detector import Gesture, GestureDetector
from tilt_detector import TiltMonitor

# ============== Model ==============
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = Path(__file__).parent / "hand_landmarker.task"

app = Flask(__name__)

# Shared state (written by capture thread, read by /video_feed)
_frame_lock = threading.Lock()
_latest_frame_jpeg: bytes | None = None
_stop_thread = False


def _ensure_model():
    if MODEL_PATH.exists():
        return str(MODEL_PATH)
    print("Downloading hand_landmarker.model (first run)...")
    try:
        import urllib.request
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        return str(MODEL_PATH)
    except Exception as e:
        print(f"Download failed: {e}")
        raise


def _safe_lm(lm, attr, default=0.0):
    v = getattr(lm, attr, None)
    return float(v) if v is not None else default


def _to_safe_landmarks(hand_lms):
    if not hand_lms or len(hand_lms) < 21:
        return None

    class Lm:
        def __init__(self, m):
            self.x = _safe_lm(m, "x")
            self.y = _safe_lm(m, "y")
            self.z = _safe_lm(m, "z")

    return [Lm(m) for m in hand_lms]


def _play_beep():
    try:
        import winsound
        winsound.Beep(config.BEEP_FREQUENCY_HZ, config.BEEP_DURATION_MS)
    except Exception:
        pass


def _speak(text: str):
    def _do():
        try:
            import pyttsx3
            eng = pyttsx3.init()
            eng.say(text)
            eng.runAndWait()
        except Exception:
            pass
    threading.Thread(target=_do, daemon=True).start()


def _capture_loop():
    """Background thread: capture webcam, process with MediaPipe, encode JPEG."""
    global _latest_frame_jpeg, _stop_thread

    model_path = _ensure_model()
    base_opts = base_options.BaseOptions(model_asset_path=model_path)
    options = hand_landmarker.HandLandmarkerOptions(
        base_options=base_opts,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        running_mode=vision.RunningMode.VIDEO,
    )
    landmarker = hand_landmarker.HandLandmarker.create_from_options(options)
    gesture_detector = GestureDetector()
    tilt_monitor = TiltMonitor()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam.")
        return

    frame_count = 0

    while not _stop_thread:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        mp_img = mp_image.Image(image_format=mp_image.ImageFormat.SRGB, data=rgb)
        ts = int(frame_count * 1000 / 30)
        frame_count += 1
        result = landmarker.detect_for_video(mp_img, ts)

        gesture_text = ""
        gesture = Gesture.NONE
        angle_deg = None
        spill_state = "safe"

        for hand_lms in result.hand_landmarks:
            safe = _to_safe_landmarks(hand_lms)
            if safe is None:
                continue

            mp_drawing.draw_landmarks(
                frame,
                hand_lms,
                hand_landmarker.HandLandmarksConnections.HAND_CONNECTIONS,
            )

            gesture = gesture_detector.detect(safe)
            if gesture != Gesture.NONE:
                gesture_text = gesture.value.capitalize()
                if gesture_detector.should_announce(gesture):
                    _speak(gesture_text)

            angle_deg, spill_state = tilt_monitor.check_and_trigger(
                safe, on_warning=_play_beep
            )

        if gesture_text:
            cv2.putText(frame, f"Gesture: {gesture_text}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

        if angle_deg is not None:
            cv2.putText(frame, f"Angle: {angle_deg:.1f} deg", (20, h - 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            state_text = f"Status: {spill_state.upper()}"
            color = (0, 255, 0) if spill_state == "safe" else (0, 0, 255)
            cv2.putText(frame, state_text, (20, h - 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        if spill_state == "spill":
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, h - 55), (w, h), (0, 0, 255), -1)
            cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
            cv2.putText(frame, "SPILL ALERT! KEEP HAND LEVEL", (20, h - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

        _, jpeg = cv2.imencode(".jpg", frame)
        with _frame_lock:
            _latest_frame_jpeg = jpeg.tobytes()

    cap.release()


def _generate_frames():
    """MJPEG stream generator."""
    while True:
        with _frame_lock:
            if _latest_frame_jpeg:
                frame = _latest_frame_jpeg
            else:
                frame = None
        if frame:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            )
        else:
            import time
            time.sleep(0.05)


HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>AI Vision - Gestures & Spill Warning</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', system-ui, sans-serif;
            background: #1a1a2e;
            color: #eee;
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            align-items: center;
            padding: 2rem;
        }
        h1 {
            margin-bottom: 1rem;
            font-size: 1.5rem;
            font-weight: 600;
        }
        .video-container {
            position: relative;
            border-radius: 12px;
            overflow: hidden;
            box-shadow: 0 8px 32px rgba(0,0,0,0.4);
        }
        .video-container img {
            display: block;
            max-width: 100%;
            height: auto;
        }
        .info {
            margin-top: 1rem;
            font-size: 0.9rem;
            opacity: 0.8;
        }
    </style>
</head>
<body>
    <h1>AI Vision – Gestures & Spill Warning</h1>
    <div class="video-container">
        <img src="/video_feed" alt="Live video feed">
    </div>
    <p class="info">Right hand only. SAFE: 85°–115°. Spill alert after 5+ consecutive breach frames.</p>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/video_feed")
def video_feed():
    return Response(
        _generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


def main():
    global _stop_thread
    t = threading.Thread(target=_capture_loop, daemon=True)
    t.start()

    try:
        app.run(host="0.0.0.0", port=5000, threaded=True, debug=False)
    finally:
        _stop_thread = True
        t.join(timeout=2.0)


if __name__ == "__main__":
    main()
