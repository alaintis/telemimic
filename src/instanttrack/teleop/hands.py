"""Dex3-1 hand control for live G1 PICO teleoperation.

Motor slot order, gains and joint limits follow Unitree's Dex3-1 description.
Left and right hands swap index and middle motor slots on the Dex3-1 bus (slots 3-4 vs 5-6)
and mirror joint signs. Default pose is wide open; squeezing a controller's index-finger
front trigger proportionally closes that side's hand into a 3-finger grasp.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HAND_SIDES = ("left", "right")
HAND_INPUT_SOURCES = ("trigger", "grip")

# HandCmd_/HandState_ motor slot 0..6, in wire order (unitree-hands.yaml).
DEX3_MOTORS = {
    "left": (
        "left_hand_thumb_0_joint",
        "left_hand_thumb_1_joint",
        "left_hand_thumb_2_joint",
        "left_hand_middle_0_joint",
        "left_hand_middle_1_joint",
        "left_hand_index_0_joint",
        "left_hand_index_1_joint",
    ),
    "right": (
        "right_hand_thumb_0_joint",
        "right_hand_thumb_1_joint",
        "right_hand_thumb_2_joint",
        "right_hand_index_0_joint",
        "right_hand_index_1_joint",
        "right_hand_middle_0_joint",
        "right_hand_middle_1_joint",
    ),
}

# Authoritative URDF position limits (rad) in wire slot order.
# Note: thumb_1 uses the tighter URDF limit (0.61086523 rad), not the wider MJCF value (0.7243).
DEX3_LIMITS = {
    "left": np.array([
        (-1.04719755, 1.04719755),
        (-0.61086523, 1.04719755),
        (0.0, 1.74532925),
        (-1.57079632, 0.0),
        (-1.74532925, 0.0),
        (-1.57079632, 0.0),
        (-1.74532925, 0.0),
    ], dtype=np.float64),
    "right": np.array([
        (-1.04719755, 1.04719755),
        (-1.04719755, 0.61086523),
        (-1.74532925, 0.0),
        (0.0, 1.57079632),
        (0.0, 1.74532925),
        (0.0, 1.57079632),
        (0.0, 1.74532925),
    ], dtype=np.float64),
}

# Gains from unitree-hands.yaml (xr_teleoperate Dex3_1_Controller) and URDF effort bounds (Nm).
DEX3_KP = 1.5
DEX3_KD = 0.2
DEX3_EFFORT = np.array([2.45, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4], dtype=np.float64)

# Wide-open default (fingers straight, thumb pulled comfortably open) and zero-self-contact grasp.
OPEN_POSE = {
    "left": np.array([0.0, -0.35, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
    "right": np.array([0.0, 0.35, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
}
CLOSED_POSE = {
    "left": np.array([0.0, 0.80, 1.25, -1.35, -1.45, -1.35, -1.45], dtype=np.float64),
    "right": np.array([0.0, -0.80, -1.25, 1.35, 1.45, 1.35, 1.45], dtype=np.float64),
}


@dataclass(frozen=True)
class HandCommand:
    """One hand's joint-space PD command for the current control tick."""

    q: np.ndarray
    kp: float
    kd: float
    active: bool
    grasp: float


def parse_hand_sides(spec: str) -> tuple[str, ...]:
    """Parse --hands value ('left,right', 'left', 'right', 'none', or '')."""
    cleaned = spec.strip().lower()
    if cleaned in ("", "none", "off"):
        return ()
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    unknown = [p for p in parts if p not in HAND_SIDES]
    if unknown:
        raise ValueError(f"Unknown hand side(s): {', '.join(unknown)}. Expected left, right, or none.")
    # Preserve canonical (left, right) order without duplicates.
    return tuple(s for s in HAND_SIDES if s in parts)


def read_pico_hand_inputs(sdk, source: str = "trigger", *, require_body: bool = True) -> dict[str, float | None]:
    """Read analog [0, 1] grab inputs from XRoboToolkit for both controllers.

    source='trigger' reads the index-finger front trigger (get_left_trigger / get_right_trigger).
    source='grip' reads the lower side grip button (get_left_grip / get_right_grip).
    Missing methods or non-finite values return None so the controller holds that side's grasp.
    """
    if source not in HAND_INPUT_SOURCES:
        raise ValueError(f"Unknown hand input source {source!r}; expected one of {HAND_INPUT_SOURCES}")
    avail = getattr(sdk, "is_body_data_available", None)
    if require_body and avail is not None:
        try:
            if not avail():
                return {side: None for side in HAND_SIDES}
        except Exception:
            return {side: None for side in HAND_SIDES}
    out: dict[str, float | None] = {}
    for side in HAND_SIDES:
        fn = getattr(sdk, f"get_{side}_{source}", None)
        if fn is None:
            out[side] = None
            continue
        try:
            val = float(fn())
        except Exception:
            out[side] = None
            continue
        out[side] = val if np.isfinite(val) else None
    return out


def clamp_hand_target(side: str, q: np.ndarray) -> np.ndarray:
    """Clamp a 7-joint hand target (wire order) to authoritative URDF limits."""
    lo, hi = DEX3_LIMITS[side].T
    return np.clip(np.asarray(q, dtype=np.float64), lo, hi)


def grasp_pose(side: str, grasp: float) -> np.ndarray:
    """Map scalar grasp in [0, 1] (0 = wide open, 1 = closed) to 7 clamped joint targets."""
    u = float(np.clip(grasp, 0.0, 1.0)) if np.isfinite(grasp) else 0.0
    q = OPEN_POSE[side] + u * (CLOSED_POSE[side] - OPEN_POSE[side])
    return clamp_hand_target(side, q)


class HandController:
    """Stateful left/right Dex3-1 grasp controller.

    Modes:
      - 'passive': torque off (kp=0, kd=0). Tracks measured angles if provided so later
        activation starts smoothly without jumping.
      - 'open': moves smoothly to wide-open default (grasp=0.0) and holds.
      - 'follow': maps analog inputs through deadzone to [0, 1] grasp independently per side.
      - 'hold': holds the current grasp (used on A+X pause and PICO dropouts).
    """

    def __init__(
        self,
        sides: tuple[str, ...] = HAND_SIDES,
        *,
        deadzone: float = 0.05,
        max_joint_speed: float = 3.5,
        kp: float = DEX3_KP,
        kd: float = DEX3_KD,
    ):
        for s in sides:
            if s not in HAND_SIDES:
                raise ValueError(f"Unknown hand side {s!r}")
        if not (0.0 <= deadzone < 1.0):
            raise ValueError("deadzone must be in [0, 1)")
        if max_joint_speed <= 0.0:
            raise ValueError("max_joint_speed must be positive")
        self.sides = tuple(sides)
        self.deadzone = float(deadzone)
        self.max_joint_speed = float(max_joint_speed)
        self.kp = float(kp)
        self.kd = float(kd)
        self.grasp = {s: 0.0 for s in self.sides}
        self._q = {s: OPEN_POSE[s].copy() for s in self.sides}
        self._active = False

    def reset_from_measured(self, measured: dict[str, np.ndarray] | None) -> None:
        """Seed internal rate-limited targets from current measured angles."""
        if not measured:
            return
        for s in self.sides:
            if s in measured and measured[s] is not None:
                q = np.asarray(measured[s], dtype=np.float64)
                if q.shape == (7,) and np.isfinite(q).all():
                    self._q[s] = clamp_hand_target(s, q)

    def _map_input(self, raw: float | None, fallback: float) -> float:
        if raw is None or not np.isfinite(raw):
            return fallback
        x = float(np.clip(raw, 0.0, 1.0))
        if x <= self.deadzone:
            return 0.0
        return (x - self.deadzone) / (1.0 - self.deadzone)

    def step(
        self,
        mode: str,
        dt: float,
        inputs: dict[str, float | None] | None = None,
        measured: dict[str, np.ndarray] | None = None,
    ) -> dict[str, HandCommand]:
        """Advance one control tick and return a HandCommand per configured side."""
        if mode not in ("passive", "open", "follow", "hold"):
            raise ValueError(f"Unknown hand mode {mode!r}")
        if mode == "passive":
            self._active = False
            self.reset_from_measured(measured)
            return {
                s: HandCommand(q=self._q[s].copy(), kp=0.0, kd=0.0, active=False, grasp=self.grasp[s])
                for s in self.sides
            }

        if not self._active:
            # First active tick: seed from measured angles so fingers ramp smoothly from rest.
            self.reset_from_measured(measured)
            self._active = True

        max_step = self.max_joint_speed * max(float(dt), 0.0)
        out: dict[str, HandCommand] = {}
        for s in self.sides:
            if mode == "hold":
                q = clamp_hand_target(s, self._q[s])
                self._q[s] = q
                out[s] = HandCommand(q=q.copy(), kp=self.kp, kd=self.kd, active=True, grasp=self.grasp[s])
                continue
            if mode == "open":
                self.grasp[s] = 0.0
            elif mode == "follow":
                raw = None if inputs is None else inputs.get(s)
                self.grasp[s] = self._map_input(raw, self.grasp[s])

            desired = grasp_pose(s, self.grasp[s])
            if max_step > 0.0:
                delta = desired - self._q[s]
                q = self._q[s] + np.clip(delta, -max_step, max_step)
            else:
                q = desired
            q = clamp_hand_target(s, q)
            self._q[s] = q
            out[s] = HandCommand(q=q.copy(), kp=self.kp, kd=self.kd, active=True, grasp=self.grasp[s])
        return out
