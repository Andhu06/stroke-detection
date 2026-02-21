"""
Gesture recognition: Pinch, Punch, and Handshake detection.
Uses MediaPipe hand landmarks.
"""

import math
import time
from collections import deque
from enum import Enum

import config

# MediaPipe hand landmark indices
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
INDEX_BASE = 5
MIDDLE_TIP = 12


class Gesture(Enum):
    NONE = "none"
    PINCH = "pinch"
    PUNCH = "punch"
    HANDSHAKE = "handshake"


def _normalized_distance(p1, p2) -> float:
    """Euclidean distance between two normalized (x, y) points."""
    return math.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)


def _normalized_distance_3d(p1, p2) -> float:
    """3D distance including z (depth)."""
    return math.sqrt(
        (p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2 + (p1.z - p2.z) ** 2
    )


class GestureDetector:
    """Detects Pinch, Punch, and Handshake gestures."""

    def __init__(self):
        self._last_punch_time = 0
        self._wrist_z_history: deque = deque(maxlen=10)
        self._wrist_y_history: deque = deque(maxlen=30)
        self._last_gesture_time: dict = {g: 0.0 for g in Gesture}
        self._handshake_phase: str = "neutral"  # "up", "down", "neutral"
        self._handshake_peak_y: float | None = None

    def detect(self, landmarks) -> Gesture:
        """Detect current gesture from hand landmarks. Returns Gesture enum."""
        if not landmarks:
            return Gesture.NONE

        gesture = Gesture.NONE

        # 1. Pinch: thumb tip (4) and index tip (8) close together
        thumb_tip = landmarks[THUMB_TIP]
        index_tip = landmarks[INDEX_TIP]
        pinch_dist = _normalized_distance(thumb_tip, index_tip)
        if pinch_dist < config.PINCH_DISTANCE_THRESHOLD:
            gesture = Gesture.PINCH

        # 2. Punch: fast fist movement toward camera (rapid decrease in z)
        wrist = landmarks[WRIST]
        self._wrist_z_history.append(wrist.z)
        if len(self._wrist_z_history) >= 3:
            dz = self._wrist_z_history[-1] - self._wrist_z_history[0]
            if dz < -config.PUNCH_VELOCITY_THRESHOLD:
                gesture = Gesture.PUNCH

        # 3. Handshake: up/down wrist movement
        if gesture == Gesture.NONE:
            self._wrist_y_history.append(wrist.y)
            if len(self._wrist_y_history) >= 15:
                ys = list(self._wrist_y_history)
                recent = ys[-5:]
                older = ys[-15:-5]
                avg_recent = sum(p for p in recent) / len(recent)
                avg_older = sum(p for p in older) / len(older)
                dy = avg_recent - avg_older
                if abs(dy) > config.HANDSHAKE_DISPLACEMENT_THRESHOLD:
                    gesture = Gesture.HANDSHAKE

        return gesture

    def should_announce(self, gesture: Gesture) -> bool:
        """True if we should trigger TTS (cooldown respected)."""
        if gesture == Gesture.NONE:
            return False
        now = time.time()
        if now - self._last_gesture_time.get(gesture, 0) < config.GESTURE_TTS_COOLDOWN_SECONDS:
            return False
        self._last_gesture_time[gesture] = now
        return True
