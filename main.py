"""
Real-time AI Vision app: Gesture Recognition + Stroke Patient Spill Warning.
Right hand only. Wrist → middle MCP. SAFE 85°–115°. Spill after 5+ consecutive breach frames.
"""

import sys
import threading
from pathlib import Path

import cv2
import numpy as np

from mediapipe.tasks.python.core import base_options
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision.core import image as mp_image
from mediapipe.tasks.python.vision import hand_landmarker
from mediapipe.tasks.python.vision import drawing_utils as mp_drawing

import config
from gesture_detector import Gesture, GestureDetector
from tilt_detector import TiltMonitor

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = Path(__file__).parent / "hand_landmarker.task"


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
        print(f"Get it manually: {MODEL_URL}")
        sys.exit(1)


_tts_engine = None


def speak(text: str):
    def _do():
        try:
            global _tts_engine
            if _tts_engine is None:
                import pyttsx3
                _tts_engine = pyttsx3.init()
            _tts_engine.say(text)
            _tts_engine.runAndWait()
        except Exception:
            pass
    threading.Thread(target=_do, daemon=True).start()


def play_beep():
    try:
        import winsound
        winsound.Beep(config.BEEP_FREQUENCY_HZ, config.BEEP_DURATION_MS)
    except Exception:
        sys.stdout.write("\a")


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


def main():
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
        sys.exit(1)

    print("Right hand only. SAFE: 85°–115°. Spill after 5+ consecutive breach frames.")
    print("Press 'q' to quit.")
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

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
                    speak(gesture_text)

            angle_deg, spill_state = tilt_monitor.check_and_trigger(
                safe, on_warning=play_beep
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

        cv2.imshow("AI Vision - Gestures & Spill Warning", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
