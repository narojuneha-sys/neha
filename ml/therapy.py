"""
Adaptive therapy planning and LCD shutter-lens control.

Instead of a patch, the glasses darken the LCD shutter in front of the
STRONGER eye for part of every cycle, so the amblyopic eye has to do the work.
How much of the cycle is occluded (the duty cycle) and how long each session
lasts depend on severity. Both are then adjusted from how the patient
performed in recent training sessions.
"""
from dataclasses import dataclass, asdict

try:                        # real glasses: shutter driver on a serial port
    import serial           # type: ignore
except ImportError:         # simulation mode (default)
    serial = None

MAX_LEVEL = 20


@dataclass
class TherapyPlan:
    affected_eye: str        # "left" | "right" | "none"
    occluded_eye: str        # eye whose shutter is darkened
    duty_cycle: float        # fraction of each cycle the strong eye is occluded
    frequency_hz: float      # shutter alternation frequency
    session_minutes: int
    start_level: int
    note: str

    def to_dict(self):
        return asdict(self)


def make_plan(affected_eye, severity, history=None):
    """history: previous TherapySession rows for the patient, newest first."""
    history = history or []
    if affected_eye not in ("left", "right"):
        return TherapyPlan("none", "none", 0.0, 0.0, 5, _start_level(history),
                           "No amblyopia detected - optional binocular exercises only.")

    occluded = "right" if affected_eye == "left" else "left"
    duty = 0.3 + 0.5 * severity                 # 30 % .. 80 %
    minutes = int(round(10 + 20 * severity))    # 10 .. 30 min
    note = "Initial plan from screening severity."

    recent = history[:3]
    if recent:
        acc = sum(s.accuracy for s in recent) / len(recent)
        if acc > 0.85:      # weak eye coping well: harder stimuli, less occlusion
            duty -= 0.1
            note = "Recent accuracy is high - occlusion reduced, difficulty raised."
        elif acc < 0.55:    # struggling: more support, shorter sessions
            duty += 0.1
            minutes = max(8, minutes - 5)
            note = "Recent accuracy is low - occlusion increased, sessions shortened."
        else:
            note = "Progress steady - plan maintained."
    duty = round(min(0.85, max(0.2, duty)), 2)
    return TherapyPlan(affected_eye, occluded, duty, 2.0, minutes, _start_level(history), note)


def _start_level(history):
    if not history:
        return 1
    return max(1, min(MAX_LEVEL, history[0].max_level - 2))


class ShutterController:
    """Drives the two LCD shutter lenses. Without hardware it records state only."""

    def __init__(self, port=None):
        self.state = {"left": 0.0, "right": 0.0}   # 0 = clear, 1 = opaque
        self.link = serial.Serial(port, 115200, timeout=1) if (port and serial) else None

    def set(self, left, right):
        self.state = {"left": float(left), "right": float(right)}
        if self.link:
            self.link.write(f"L{int(left * 255):03d}R{int(right * 255):03d}\n".encode())
        return self.state
