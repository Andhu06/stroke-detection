"""
Configuration for the AI Vision app.
Right hand only, wrist → middle MCP angle. Safe 85°–115°.
"""

# ============== Spill Detection (Right Hand, Wrist Angle) ==============
# SAFE range: 85° – 115°
# Outside = breach. Trigger SPILL only after 5+ consecutive breach frames.
SAFE_ANGLE_MIN = 85.0
SAFE_ANGLE_MAX = 115.0
BREACH_FRAMES_THRESHOLD = 5  # Spill only after this many consecutive breach frames

# Cooldown between beeps
TILT_WARNING_COOLDOWN_SECONDS = 1.5

# ============== Gesture Recognition ==============
PINCH_DISTANCE_THRESHOLD = 0.08
PUNCH_VELOCITY_THRESHOLD = 0.015
HANDSHAKE_DISPLACEMENT_THRESHOLD = 0.08
GESTURE_TTS_COOLDOWN_SECONDS = 2.0

# ============== Audio ==============
BEEP_FREQUENCY_HZ = 2000
BEEP_DURATION_MS = 300
