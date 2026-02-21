"""
Stroke patient spill warning. Right hand only.
Wrist → middle MCP angle. SAFE: 85°–115°. Spill only after 5+ consecutive breach frames.
"""

import math
import time

import config

WRIST = 0
MIDDLE_FINGER_MCP = 9


def compute_wrist_angle_degrees(landmarks) -> float | None:
    """Wrist angle: wrist (0) → middle finger base (9). Returns 0–180°."""
    if not landmarks or len(landmarks) < 10:
        return None
    p0 = landmarks[WRIST]
    p9 = landmarks[MIDDLE_FINGER_MCP]
    dx = p9.x - p0.x
    dy = p9.y - p0.y
    a = math.degrees(math.atan2(dy, dx))
    if a < 0:
        a += 360
    if a > 180:
        a = 360 - a
    return a


def is_in_safe_range(angle_deg: float | None) -> bool:
    """True if angle is inside 85°–115°."""
    if angle_deg is None:
        return True
    return config.SAFE_ANGLE_MIN <= angle_deg <= config.SAFE_ANGLE_MAX


class TiltMonitor:
    def __init__(self):
        self._breach_counter = 0
        self._last_warning_time = 0.0

    def check_and_trigger(self, landmarks, on_warning) -> tuple[float | None, str]:
        """
        Returns (angle_deg, state).
        state: "safe" | "spill"
        Spill only after 5+ consecutive breach frames. Reset counter when back in safe range.
        """
        angle = compute_wrist_angle_degrees(landmarks)
        in_safe = is_in_safe_range(angle)

        if in_safe:
            self._breach_counter = 0
            return angle, "safe"

        self._breach_counter += 1
        if self._breach_counter >= config.BREACH_FRAMES_THRESHOLD:
            now = time.time()
            if (now - self._last_warning_time) >= config.TILT_WARNING_COOLDOWN_SECONDS:
                self._last_warning_time = now
                on_warning()
            return angle, "spill"

        return angle, "safe"  # Breach but not yet 5 frames; show safe to avoid flicker
