"""InstantTrack three-point gait planner, adapted for the TeleMimic browser runtime.
Source: ETHRoboticsClub/instantTrack-v1 at 6aaf497, teleop/teleop_3pt_live.py.
Uses the original default joystick profile, Fourier coefficients and finite-difference lookahead.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

LOWER_BODY_FRAMES, LOWER_BODY_STRIDE, NUM_LOWER_JOINTS = 10, 5, 12
LOWER_VEL_SCALE = 0.1
STANDING_LB_Q = np.array([-0.312, 0.0, 0.0, 0.669, -0.363, 0.0, -0.312, 0.0, 0.0, 0.669, -0.363, 0.0])


def _rot_to_6d(R: np.ndarray) -> np.ndarray:
    """(..., 3, 3) -> (..., 6), matching InstantTrack's interleaved first-two-columns 6D convention."""
    return R[..., :, :2].reshape(R.shape[:-2] + (6,))


@dataclass
class LowerBodyCommand:
    vx: float = 0.0  # forward/back [-1, 1] (m/s scaled)
    vy: float = 0.0  # strafe left/right [-1, 1] (m/s scaled)
    vyaw: float = 0.0  # yaw turn rate [-1, 1] (rad/s)
    crouch: float = 0.0  # crouch depth [0, 1]


# Mirror signs mapping Left leg (0..5) -> Right leg (6..11):
# [hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll]
_LEG_MIRROR_SIGN = np.array([1.0, -1.0, -1.0, 1.0, 1.0, -1.0], dtype=np.float64)


def _expand_sym_6_to_12(c6: np.ndarray) -> np.ndarray:
    """Expand (7, 6) Left-leg 3-harmonic table to (7, 12) with Right = mirror(Left(phase + pi))."""
    c_r = c6 * _LEG_MIRROR_SIGN[None, :]
    c_r[1:3] *= -1.0  # 1st harmonic flips sign under +pi phase shift
    c_r[5:7] *= -1.0  # 3rd harmonic flips sign under +pi phase shift
    return np.ascontiguousarray(np.concatenate([c6, c_r], axis=1))


def _mirror_12(c12: np.ndarray) -> np.ndarray:
    """Mirror a (7, 12) Left-strafe harmonic table into its Right-strafe counterpart."""
    out = np.empty_like(c12)
    out[:, :6] = c12[:, 6:12] * _LEG_MIRROR_SIGN[None, :]
    out[:, 6:12] = c12[:, :6] * _LEG_MIRROR_SIGN[None, :]
    return np.ascontiguousarray(out)


def _mirror_12_phase_pi(c12: np.ndarray) -> np.ndarray:
    """Mirror a (7, 12) Left-turn delta into its Right-turn counterpart keeping L-swing at phase=0."""
    out = _mirror_12(c12)
    out[1:3] *= -1.0  # 1st harmonic flips sign under +pi phase shift
    out[5:7] *= -1.0  # 3rd harmonic flips sign under +pi phase shift
    return np.ascontiguousarray(out)


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _euler_xyz_mat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Fast 3x3 extrinsic XYZ rotation matrix using scalar math."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float32,
    )


# 3-harmonic Fourier gait tables (rows: [dc, cos1, sin1, cos2, sin2, cos3, sin3]),
# fitted to human-like G1 locomotion cycles (upright stance extension, two-peak knee swing,
# in-phase hip-roll weight shift, heel-strike/toe-off ankle shaping) and tuned in MuJoCo.
_FWD_SLOW_12 = _expand_sym_6_to_12(
    np.array(
        [
            [-0.053, 0.014, 0.221, 0.393, -0.190, 0.059],
            [-0.030, 0.162, -0.043, 0.428, -0.103, -0.065],
            [-0.301, 0.092, 0.017, -0.026, 0.143, -0.045],
            [-0.035, 0.040, 0.001, 0.304, 0.047, 0.033],
            [-0.019, -0.019, 0.006, -0.075, 0.009, 0.011],
            [-0.032, 0.010, -0.007, 0.124, 0.060, 0.012],
            [-0.023, -0.025, 0.016, 0.025, -0.011, 0.024],
        ],
        dtype=np.float64,
    )
)
_FWD_FAST_12 = _expand_sym_6_to_12(
    np.array(
        [
            [-0.022, -0.005, 0.165, 0.475, -0.213, 0.064],
            [-0.038, 0.158, -0.012, 0.422, -0.013, -0.048],
            [-0.472, 0.080, 0.060, 0.005, 0.102, -0.020],
            [-0.058, 0.016, 0.015, 0.312, 0.072, 0.026],
            [0.032, -0.018, 0.007, -0.212, -0.027, 0.008],
            [-0.038, -0.014, -0.009, 0.080, 0.048, 0.011],
            [-0.009, -0.023, 0.008, 0.011, -0.054, 0.020],
        ],
        dtype=np.float64,
    )
)
_BWD_SLOW_12 = _expand_sym_6_to_12(
    np.array(
        [
            [-0.146, 0.000, 0.189, 0.510, -0.277, 0.032],
            [0.025, 0.136, -0.020, 0.336, -0.075, -0.086],
            [0.338, -0.065, -0.046, 0.008, -0.156, 0.028],
            [0.004, 0.025, -0.010, 0.222, 0.036, 0.009],
            [0.041, -0.010, -0.033, 0.004, 0.011, -0.012],
            [-0.020, 0.004, 0.000, 0.071, 0.032, -0.002],
            [0.029, 0.017, -0.004, -0.055, 0.024, -0.028],
        ],
        dtype=np.float64,
    )
)
_BWD_FAST_12 = _expand_sym_6_to_12(
    np.array(
        [
            [-0.099, 0.018, 0.195, 0.537, -0.290, 0.028],
            [-0.069, 0.154, 0.007, 0.404, -0.039, -0.059],
            [0.382, -0.086, -0.071, -0.011, -0.117, 0.030],
            [-0.034, 0.023, -0.001, 0.252, 0.039, 0.027],
            [0.027, -0.010, -0.035, 0.065, 0.036, -0.007],
            [-0.013, -0.014, 0.006, 0.035, 0.024, 0.008],
            [0.003, 0.008, 0.004, -0.011, 0.029, -0.024],
        ],
        dtype=np.float64,
    )
)
_STEP_PLACE_12 = _expand_sym_6_to_12(
    np.array(
        [
            [-0.120, 0.005, 0.140, 0.450, -0.240, 0.035],
            [-0.040, 0.145, 0.000, 0.390, -0.080, -0.065],
            [0.000, 0.000, 0.000, 0.000, 0.000, 0.000],
            [-0.020, 0.020, 0.000, 0.250, 0.040, 0.020],
            [0.000, 0.000, 0.000, 0.000, 0.000, 0.000],
            [-0.010, 0.000, 0.000, 0.060, 0.025, 0.000],
            [0.000, 0.000, 0.000, 0.000, 0.000, 0.000],
        ],
        dtype=np.float64,
    )
)
def _make_strafe_left_12(sweep: float, bias: float, ankle_ratio: float = 0.55) -> np.ndarray:
    """Build an upright, strictly non-crossing side-step LEFT (7, 12) table from ``_STEP_PLACE_12``.

    Because ``bias ≈ sweep``, ``L_hip_roll - R_hip_roll = 2*(bias + sweep*sin(phase)) >= 0`` across
    the full gait cycle, keeping both feet cleanly separated (no shin/ankle crossover tripping).
    """
    c = _STEP_PLACE_12.copy()
    c[0, 1] += bias
    c[0, 7] -= bias
    c[2, 1] += sweep
    c[2, 7] -= sweep
    c[0, 5] -= ankle_ratio * bias
    c[0, 11] += ankle_ratio * bias
    c[2, 5] -= ankle_ratio * sweep
    c[2, 11] += ankle_ratio * sweep
    return np.ascontiguousarray(c)


_STRL_SLOW_12 = _make_strafe_left_12(sweep=0.24, bias=0.23)
_STRL_FAST_12 = _make_strafe_left_12(sweep=0.33, bias=0.30)
_STRR_SLOW_12 = _mirror_12(_STRL_SLOW_12)
_STRR_FAST_12 = _mirror_12(_STRL_FAST_12)

# Stacked (9, 84) flattened table for single-shot harmonic blending in _eval_batch.
_GAIT_TABLES_FLAT = np.ascontiguousarray(
    np.stack(
        [
            _FWD_SLOW_12,
            _FWD_FAST_12,
            _BWD_SLOW_12,
            _BWD_FAST_12,
            _STRL_SLOW_12,
            _STRL_FAST_12,
            _STRR_SLOW_12,
            _STRR_FAST_12,
            _STEP_PLACE_12,
        ],
        axis=0,
    ).reshape(9, 7 * NUM_LOWER_JOINTS)
)

# Data-fitted curved-walking harmonic delta per +1 rad/s left turn (104,463 curved G1 frames from bones-studio/seed,
# anti-symmetrized across L/R turns; hip_yaw columns 2 & 8 are zeroed here so hip yaw is parameterized orthogonally).
_CURVE_DELTA_L_12 = np.array(
    [
        [-0.0971, -0.0281, 0.0, 0.1736, -0.0970, 0.0968, -0.0665, -0.0666, 0.0, 0.1010, 0.0089, 0.0903],
        [-0.0904, -0.0045, 0.0, 0.0765, -0.0425, -0.0404, -0.0574, -0.0269, 0.0, 0.0688, -0.0360, 0.0504],
        [0.1011, 0.0255, 0.0, 0.0486, -0.0377, -0.0181, 0.0202, -0.0256, 0.0, 0.0301, 0.0588, -0.0037],
        [0.0393, -0.0003, 0.0, -0.0933, -0.0183, -0.0052, -0.0017, 0.0047, 0.0, -0.0519, -0.0749, -0.0179],
        [0.0369, -0.0133, 0.0, 0.0148, 0.0347, 0.0010, 0.0482, 0.0051, 0.0, 0.0080, -0.0167, -0.0082],
        [0.0080, 0.0139, 0.0, -0.0350, -0.0013, -0.0117, -0.0063, 0.0107, 0.0, 0.0357, 0.0195, -0.0136],
        [-0.0149, 0.0257, 0.0, 0.0081, 0.0221, 0.0039, 0.0341, 0.0252, 0.0, -0.0068, -0.0502, -0.0036],
    ],
    dtype=np.float64,
)
_CURVE_DELTA_R_12 = _mirror_12_phase_pi(_CURVE_DELTA_L_12)
_CURVE_DELTA_L_FLAT = np.ascontiguousarray(_CURVE_DELTA_L_12.reshape(7 * NUM_LOWER_JOINTS))
_CURVE_DELTA_R_FLAT = np.ascontiguousarray(_CURVE_DELTA_R_12.reshape(7 * NUM_LOWER_JOINTS))

# Full squat delta relative to STANDING_LB_Q at crouch=1.0 (reaches ~0.48 m pelvis height).
_SQUAT_DELTA = np.array(
    [-1.15, 0.04, 0.0, 1.38, -0.36, 0.08, -1.15, -0.04, 0.0, 1.38, -0.36, -0.08],
    dtype=np.float64,
)
# Sagittal posture bridge between _STEP_PLACE_12 at double-support (phase=pi/2) and STANDING_LB_Q,
# removing the ~7 cm vertical knee pop/drop when transitioning into and out of standing.
_STAND_POSTURE_BRIDGE = (STANDING_LB_Q - (_STEP_PLACE_12[0] - _STEP_PLACE_12[3])) * np.array(
    [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0],
    dtype=np.float64,
)
_DEG2RAD = math.pi / 180.0


class LowerBodyPlanner:
    """Deterministic multi-harmonic 10x100ms 12-DoF G1 lower-body gait generator.

    Produces smooth standing, walking (forward/backward/strafe/diagonal), curved walking,
    on-the-spot stepping turns, and squatting trajectories in pure NumPy (< 0.5 ms/tick)
    with no learned weights, or replays a recorded 50 Hz lower-body clip.

    Unitree G1 lower-body joint order (12 DoF):
      0: L_hip_pitch, 1: L_hip_roll, 2: L_hip_yaw, 3: L_knee, 4: L_ankle_pitch, 5: L_ankle_roll
      6: R_hip_pitch, 7: R_hip_roll, 8: R_hip_yaw, 9: R_knee, 10: R_ankle_pitch, 11: R_ankle_roll
    """

    def __init__(
        self,
        dt: float = 0.02,
        step_freq_hz: float = 1.35,
        max_yaw_rate: float = 1.2,
        pelvis_tilt_scale: float = 1.0,
        # Curved-walking biomechanics (fitted from bones-studio/seed G1 clips + closed-loop MuJoCo tuning)
        curve_data_gain: float = 1.0731,
        curve_bank_roll_deg: float = 10.4131,
        curve_hip_bank: float = 0.0213,
        curve_ankle_bank: float = 0.0855,
        curve_stance_widen: float = 0.1204,
        trans_stance_widen: float = 0.0336,
        curve_crouch_gain: float = 0.0018,
        curve_stride_asym: float = 0.1143,
        curve_pitch_deg: float = 0.7587,
        yaw_sin_move: float = 0.2939,
        yaw_cos_move: float = 0.0327,
        yaw_sin_place: float = 0.19,
        yaw_dc_curve: float = -0.0183,
        turn_freq_boost: float = 0.1236,
        # Coupled speed-vs-turn envelope (preserves 100% straight speed and 100% in-place turn rate)
        fwd_turn_slowdown: float = 0.0547,
        bwd_turn_slowdown: float = 0.1998,
        strafe_turn_slowdown: float = 0.035,
        yaw_fwd_scale: float = 0.9985,
        yaw_bwd_scale: float = 0.6186,
        yaw_strafe_scale: float = 0.5617,
        # Transition dynamics & exact finite-difference lookahead velocities
        max_vx_accel: float = 1.4,
        max_vx_stop_decel: float | None = None,
        max_vx_decel: float = 3.0,
        max_vy_accel: float | None = None,
        max_vy_rate: float = 2.436,
        max_vyaw_rate: float = 2.656,
        max_crouch_rate: float = 1.2216,
        use_exact_fd_qd: bool = True,
        rise_t: float = 0.32,
        fall_t: float = 0.28,
        w_move_hi: float = 0.35,
        phase_aware_stop: bool = True,
        reverse_plant_s: float = 0.28,
        stand_posture_bridge: float = 1.0,
        max_heading_lead: float = 0.30,
        gait_ramp: str = "quintic",
        stick_scale: float = 1.0,
    ):
        self.dt = float(dt)
        self.step_freq_hz = float(step_freq_hz)
        self._freq_scale = self.step_freq_hz / 1.35
        self.max_yaw_rate = float(max_yaw_rate)
        self.pelvis_tilt_scale = float(pelvis_tilt_scale)

        self.curve_data_gain = float(curve_data_gain)
        self.curve_bank_roll_deg = float(curve_bank_roll_deg)
        self.curve_hip_bank = float(curve_hip_bank)
        self.curve_ankle_bank = float(curve_ankle_bank)
        self.curve_stance_widen = float(curve_stance_widen)
        self.trans_stance_widen = float(trans_stance_widen)
        self.curve_crouch_gain = float(curve_crouch_gain)
        self.curve_stride_asym = float(curve_stride_asym)
        self.curve_pitch_deg = float(curve_pitch_deg)
        self.yaw_sin_move = float(yaw_sin_move)
        self.yaw_cos_move = float(yaw_cos_move)
        self.yaw_sin_place = float(yaw_sin_place)
        self.yaw_dc_curve = float(yaw_dc_curve)
        self.turn_freq_boost = float(turn_freq_boost)

        self.fwd_turn_slowdown = float(fwd_turn_slowdown)
        self.bwd_turn_slowdown = float(bwd_turn_slowdown)
        self.strafe_turn_slowdown = float(strafe_turn_slowdown)
        self.yaw_fwd_scale = float(yaw_fwd_scale)
        self.yaw_bwd_scale = float(yaw_bwd_scale)
        self.yaw_strafe_scale = float(yaw_strafe_scale)

        self.max_vx_accel = float(max_vx_accel)
        self.max_vx_decel = float(max_vx_decel)
        self.max_vx_stop_decel = (
            min(2.6, self.max_vx_decel) if max_vx_stop_decel is None else float(max_vx_stop_decel)
        )
        self.max_vy_rate = float(max_vy_rate)
        self.max_vy_accel = min(1.6, self.max_vy_rate) if max_vy_accel is None else float(max_vy_accel)
        self.max_vyaw_rate = float(max_vyaw_rate)
        self.max_crouch_rate = float(max_crouch_rate)
        self.use_exact_fd_qd = bool(use_exact_fd_qd)
        self.rise_t = float(rise_t)
        self.fall_t = float(fall_t)
        self.w_move_hi = float(w_move_hi)
        self.phase_aware_stop = bool(phase_aware_stop)
        self.reverse_plant_s = float(reverse_plant_s)
        self.stand_posture_bridge = float(stand_posture_bridge)
        self.max_heading_lead = float(max_heading_lead)
        if gait_ramp not in ("linear", "quadratic", "quintic"):
            raise ValueError(f"Unknown gait ramp {gait_ramp!r}")
        self.gait_ramp = gait_ramp
        self.stick_scale = float(stick_scale)

        self._steps_k = np.arange(LOWER_BODY_FRAMES, dtype=np.float64) * LOWER_BODY_STRIDE
        self._dt_k = self._steps_k * self.dt
        self._dt_step = float(LOWER_BODY_STRIDE * self.dt)
        self._B = np.empty((LOWER_BODY_FRAMES, 7), dtype=np.float64)
        self._B[:, 0] = 1.0
        self._dB = np.empty((LOWER_BODY_FRAMES, 7), dtype=np.float64)
        self._dB[:, 0] = 0.0
        self._W = np.empty((LOWER_BODY_FRAMES, 9), dtype=np.float64)
        self._ph_k = np.empty(LOWER_BODY_FRAMES, dtype=np.float64)
        self._stand_q = np.tile(STANDING_LB_Q.astype(np.float32), (LOWER_BODY_FRAMES, 1))
        self._zero_qd = np.zeros((LOWER_BODY_FRAMES, NUM_LOWER_JOINTS), dtype=np.float32)
        self.phase = 0.5 * math.pi if self.phase_aware_stop else 0.0  # gait phase in radians (pi/2 = double support)
        self.heading = 0.0  # target pelvis yaw (rad)
        self.cmd = LowerBodyCommand()
        self._gait_amp = 0.0  # smooth 0..1 envelope between standing/squat and stepping
        self._pause_x = 0.0  # remaining two-foot plant pause on vx reversal (s)
        self._pause_y = 0.0  # remaining two-foot plant pause on vy reversal (s)
        self._clip_q: np.ndarray | None = None
        self._clip_qd: np.ndarray | None = None
        self._clip_idx = 0

    def reset(self, heading: float = 0.0) -> None:
        self.phase = 0.5 * math.pi if self.phase_aware_stop else 0.0
        self.heading = float(heading)
        self.cmd = LowerBodyCommand()
        self._gait_amp = 0.0
        self._pause_x = 0.0
        self._pause_y = 0.0
        self._clip_idx = 0

    def load_clip(self, q_lb: np.ndarray, qd_lb: np.ndarray | None = None) -> None:
        """Optionally supply a 50 Hz lower-body clip (T, 12) for clip-replay mode."""
        q_lb = np.asarray(q_lb, dtype=np.float64)
        if q_lb.ndim != 2 or q_lb.shape[1] != NUM_LOWER_JOINTS:
            raise ValueError(f"Expected (T, 12) lower-body clip, got {q_lb.shape}")
        self._clip_q = q_lb
        if qd_lb is None:
            self._clip_qd = np.gradient(q_lb, self.dt, axis=0)
        else:
            self._clip_qd = np.asarray(qd_lb, dtype=np.float64)
        self._clip_idx = 0

    def clear_clip(self) -> None:
        self._clip_q = self._clip_qd = None
        self._clip_idx = 0

    def _effective_cmd_scalar(self, vx: float, vy: float, vyaw: float) -> tuple[float, float, float]:
        """Apply smooth speed-vs-turn coupling while leaving pure straight and pure in-place turns untouched."""
        ay = abs(vyaw)
        if ay <= 1e-6:
            return vx, vy, vyaw
        if vx > 0.0 and self.fwd_turn_slowdown > 0.0:
            vx = vx * max(0.25, 1.0 - self.fwd_turn_slowdown * ay)
        elif vx < 0.0 and self.bwd_turn_slowdown > 0.0:
            vx = vx * max(0.25, 1.0 - self.bwd_turn_slowdown * ay)
        if abs(vy) > 0.0 and self.strafe_turn_slowdown > 0.0:
            vy = vy * max(0.25, 1.0 - self.strafe_turn_slowdown * ay)
        speed = min(1.0, math.hypot(vx, vy))
        if speed > 0.05:
            inv_s2 = 1.0 / (speed * speed)
            wf = (vx * vx * inv_s2) if vx > 0.0 else 0.0
            wb = (vx * vx * inv_s2) if vx < 0.0 else 0.0
            ws = vy * vy * inv_s2
            yaw_scale = wf * self.yaw_fwd_scale + wb * self.yaw_bwd_scale + ws * self.yaw_strafe_scale
            vyaw = vyaw * (1.0 + speed * (yaw_scale - 1.0))
        return vx, vy, vyaw

    def _effective_cmd_vec(
        self, vx: np.ndarray, vy: np.ndarray, vyaw: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ay = np.abs(vyaw)
        if float(ay.max()) <= 1e-6:
            return vx, vy, vyaw
        vx_e = vx.copy()
        vy_e = vy.copy()
        if self.fwd_turn_slowdown > 0.0:
            vx_e = np.where(vx_e > 0.0, vx_e * np.maximum(0.25, 1.0 - self.fwd_turn_slowdown * ay), vx_e)
        if self.bwd_turn_slowdown > 0.0:
            vx_e = np.where(vx_e < 0.0, vx_e * np.maximum(0.25, 1.0 - self.bwd_turn_slowdown * ay), vx_e)
        if self.strafe_turn_slowdown > 0.0:
            vy_e = vy_e * np.maximum(0.25, 1.0 - self.strafe_turn_slowdown * ay)
        speed = np.minimum(1.0, np.hypot(vx_e, vy_e))
        s_safe = np.maximum(speed, 1e-6)
        inv_s2 = 1.0 / (s_safe * s_safe)
        vx_pos = np.maximum(0.0, vx_e)
        vx_neg = np.maximum(0.0, -vx_e)
        wf = (vx_pos * vx_pos) * inv_s2
        wb = (vx_neg * vx_neg) * inv_s2
        ws = (vy_e * vy_e) * inv_s2
        yaw_scale = wf * self.yaw_fwd_scale + wb * self.yaw_bwd_scale + ws * self.yaw_strafe_scale
        vyaw_e = np.where(speed > 0.05, vyaw * (1.0 + speed * (yaw_scale - 1.0)), vyaw)
        return vx_e, vy_e, vyaw_e

    def _w_move_scalar(self, speed: float) -> float:
        span = max(self.w_move_hi - 0.03, 1e-3)
        u = min(1.0, max(0.0, (speed - 0.03) / span))
        return u * u * (3.0 - 2.0 * u)

    def _w_move_vec(self, speed: np.ndarray) -> np.ndarray:
        span = max(self.w_move_hi - 0.03, 1e-3)
        u = np.minimum(1.0, np.maximum(0.0, (speed - 0.03) * (1.0 / span)))
        return u * u * (3.0 - 2.0 * u)

    def _freq_hz_scalar(self, vx: float, vy: float, vyaw: float) -> float:
        vx, vy, vyaw = self._effective_cmd_scalar(vx, vy, vyaw)
        speed = min(1.0, math.hypot(vx, vy))
        if speed > 0.05:
            inv_s2 = 1.0 / (speed * speed)
            wf = (vx * vx * inv_s2) if vx > 0.0 else 0.0
            wb = (vx * vx * inv_s2) if vx < 0.0 else 0.0
            ws = vy * vy * inv_s2
            w_move = self._w_move_scalar(speed)
            f = (
                wf * (0.52 + 0.66 * speed)
                + wb * (0.58 + 0.56 * speed)
                + ws * (1.12 + 0.38 * speed)
                + self.turn_freq_boost * w_move * abs(vyaw)
            )
            return self._freq_scale * f
        if abs(vyaw) > 0.05:
            return self._freq_scale * 1.15
        return self._freq_scale * 0.85

    def _freq_hz(self, vx: np.ndarray, vy: np.ndarray, vyaw: np.ndarray) -> np.ndarray:
        vx, vy, vyaw = self._effective_cmd_vec(vx, vy, vyaw)
        speed = np.minimum(1.0, np.hypot(vx, vy))
        s_safe = np.maximum(speed, 1e-6)
        inv_s2 = 1.0 / (s_safe * s_safe)
        vx_pos = np.maximum(0.0, vx)
        vx_neg = np.maximum(0.0, -vx)
        wf = (vx_pos * vx_pos) * inv_s2
        wb = (vx_neg * vx_neg) * inv_s2
        ws = (vy * vy) * inv_s2
        w_move = self._w_move_vec(speed)
        f_walk = (
            wf * (0.52 + 0.66 * speed)
            + wb * (0.58 + 0.56 * speed)
            + ws * (1.12 + 0.38 * speed)
            + self.turn_freq_boost * w_move * np.abs(vyaw)
        )
        return self._freq_scale * np.where(speed > 0.05, f_walk, np.where(np.abs(vyaw) > 0.05, 1.15, 0.85))

    def _eval_batch(
        self,
        phase: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
        vyaw: np.ndarray,
        crouch: np.ndarray,
        gait_amp: np.ndarray,
        omega: np.ndarray,
        damp_dt: np.ndarray,
        dcrouch_dt: np.ndarray,
        trans_mag: np.ndarray | None = None,
        stopping: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Vectorized evaluation of ``(lb_q (N,12), lb_qd (N,12), roll0, pitch0)``."""
        n = phase.shape[0]
        c = np.minimum(1.0, np.maximum(0.0, crouch))
        progress = np.clip(gait_amp, 0.0, 1.0)
        if self.gait_ramp == "quadratic":
            amp = np.where(progress < 0.5, 2.0 * progress**2, 1.0 - 2.0 * (1.0 - progress) ** 2)
            damp_eff = damp_dt * (4.0 * np.minimum(progress, 1.0 - progress))
        elif self.gait_ramp == "quintic":
            # Zero slope and curvature at both ends of a full transition.
            amp = progress**3 * (10.0 + progress * (-15.0 + 6.0 * progress))
            damp_eff = damp_dt * (30.0 * progress**2 * (1.0 - progress) ** 2)
        else:
            amp = progress
            damp_eff = damp_dt
        q_base = STANDING_LB_Q + c[:, None] * _SQUAT_DELTA
        dq_base_dt = dcrouch_dt[:, None] * _SQUAT_DELTA
        p_pitch_base = (12.5 * _DEG2RAD) * float(c[0])

        if float(progress.max()) <= 1e-4 and float(np.abs(damp_dt).max()) <= 1e-4:
            pitch0 = float(self.pelvis_tilt_scale * p_pitch_base)
            return q_base.astype(np.float32), dq_base_dt.astype(np.float32), 0.0, pitch0

        vx, vy, vyaw = self._effective_cmd_vec(vx, vy, vyaw)
        speed = np.minimum(1.0, np.hypot(vx, vy))
        s_safe = np.maximum(speed, 1e-6)
        inv_s2 = 1.0 / (s_safe * s_safe)
        vx_pos = np.maximum(0.0, vx)
        vx_neg = np.maximum(0.0, -vx)
        wf = (vx_pos * vx_pos) * inv_s2
        wb = (vx_neg * vx_neg) * inv_s2
        ws = (vy * vy) * inv_s2
        w_move = self._w_move_vec(speed)

        u_fwd = np.minimum(1.0, np.maximum(0.0, (speed - 0.20) * 1.25))
        u_bwd = np.minimum(1.0, np.maximum(0.0, (speed - 0.40) * (1.0 / 0.60)))
        u_str = u_bwd
        is_left = vy >= 0.0

        W = self._W if n == LOWER_BODY_FRAMES else np.empty((n, 9), dtype=np.float64)
        wm_wf = w_move * wf
        wm_wb = w_move * wb
        wm_ws = w_move * ws
        W[:, 0] = wm_wf * (1.0 - u_fwd)
        W[:, 1] = wm_wf * u_fwd
        W[:, 2] = wm_wb * (1.0 - u_bwd)
        W[:, 3] = wm_wb * u_bwd
        W[:, 4] = np.where(is_left, wm_ws * (1.0 - u_str), 0.0)
        W[:, 5] = np.where(is_left, wm_ws * u_str, 0.0)
        W[:, 6] = np.where(is_left, 0.0, wm_ws * (1.0 - u_str))
        W[:, 7] = np.where(is_left, 0.0, wm_ws * u_str)
        W[:, 8] = 1.0 - w_move

        # Single compact contraction: (N, 9) @ (9, 84) -> (N, 7, 12).
        C_flat = W @ _GAIT_TABLES_FLAT
        abs_vyaw = np.abs(vyaw)
        has_yaw = float(abs_vyaw.max()) > 1e-4

        # Blend real G1 curved-walking harmonic delta proportionally to forward speed & turn rate.
        if has_yaw and self.curve_data_gain > 1e-6:
            curve_w = self.curve_data_gain * wm_wf * speed * (self.max_yaw_rate / 1.0)
            w_cl = np.where(vyaw > 0.0, curve_w * vyaw, 0.0)
            w_cr = np.where(vyaw < 0.0, curve_w * (-vyaw), 0.0)
            C_flat = C_flat + w_cl[:, None] * _CURVE_DELTA_L_FLAT[None, :] + w_cr[:, None] * _CURVE_DELTA_R_FLAT[None, :]

        C = C_flat.reshape(n, 7, NUM_LOWER_JOINTS)

        c1, s1 = np.cos(phase), np.sin(phase)
        c2 = c1 * c1 - s1 * s1
        s2 = 2.0 * s1 * c1
        c3 = c1 * c2 - s1 * s2
        s3 = s1 * c2 + c1 * s2

        if n == LOWER_BODY_FRAMES:
            B, dB = self._B, self._dB
        else:
            B = np.empty((n, 7), dtype=np.float64)
            B[:, 0] = 1.0
            dB = np.empty((n, 7), dtype=np.float64)
            dB[:, 0] = 0.0
        B[:, 1], B[:, 2], B[:, 3], B[:, 4], B[:, 5], B[:, 6] = c1, s1, c2, s2, c3, s3
        dB[:, 1], dB[:, 2] = -s1, c1
        dB[:, 3], dB[:, 4] = -2.0 * s2, 2.0 * c2
        dB[:, 5], dB[:, 6] = -3.0 * s3, 3.0 * c3

        q_walk = np.einsum("nh,nhj->nj", B, C)
        dq_walk = np.einsum("nh,nhj->nj", dB, C)

        # Smooth diagonal lateral sweep + slight foot-clearance abduction so diagonal walks match stick angle.
        diag_mix = (2.0 * np.abs(vx * vy) * inv_s2) * w_move
        if float(diag_mix.max()) > 1e-4:
            diag_sy = 0.15 * np.sign(vy) * speed * diag_mix
            q_walk[:, 1] += diag_sy * s1 + 0.035 * diag_mix
            q_walk[:, 7] -= diag_sy * s1 + 0.035 * diag_mix
            q_walk[:, 5] -= 0.40 * diag_sy * s1
            q_walk[:, 11] += 0.40 * diag_sy * s1
            dq_walk[:, 1] += diag_sy * c1
            dq_walk[:, 7] -= diag_sy * c1
            dq_walk[:, 5] -= 0.40 * diag_sy * c1
            dq_walk[:, 11] += 0.40 * diag_sy * c1

        # Hip yaw + curved-walking biomechanics (inward banking, wider stance, stride asymmetry, slight CoM drop).
        if has_yaw:
            yaw_s = ((1.0 - w_move) * self.yaw_sin_place + w_move * self.yaw_sin_move) * vyaw
            q_walk[:, 2] += yaw_s * s1
            q_walk[:, 8] -= yaw_s * s1
            dq_walk[:, 2] += yaw_s * c1
            dq_walk[:, 8] -= yaw_s * c1

            if abs(self.yaw_cos_move) > 1e-6:
                yaw_c = (w_move * self.yaw_cos_move) * vyaw
                q_walk[:, 2] += yaw_c * c1
                q_walk[:, 8] -= yaw_c * c1
                dq_walk[:, 2] -= yaw_c * s1
                dq_walk[:, 8] += yaw_c * s1

            if abs(self.yaw_dc_curve) > 1e-6:
                ydc = (w_move * self.yaw_dc_curve) * vyaw
                q_walk[:, 2] += ydc
                q_walk[:, 8] += ydc

            cent = vx * vyaw  # signed centripetal proxy (+ for fwd+left or bwd+right)
            if abs(self.curve_hip_bank) > 1e-6:
                hb = -self.curve_hip_bank * cent
                q_walk[:, 1] += hb
                q_walk[:, 7] += hb
            if abs(self.curve_ankle_bank) > 1e-6:
                ab = self.curve_ankle_bank * cent
                q_walk[:, 5] += ab
                q_walk[:, 11] += ab
            if abs(self.curve_stride_asym) > 1e-6:
                asym = self.curve_stride_asym * cent
                q_walk[:, 0] += asym * s1
                q_walk[:, 6] += asym * s1
                dq_walk[:, 0] += asym * c1
                dq_walk[:, 6] += asym * c1
            if self.curve_stance_widen > 1e-6:
                w_st = self.curve_stance_widen * w_move * abs_vyaw
                q_walk[:, 1] += w_st
                q_walk[:, 7] -= w_st
                q_walk[:, 5] -= 0.5 * w_st
                q_walk[:, 11] += 0.5 * w_st
            if self.curve_crouch_gain > 1e-6:
                cc = (self.curve_crouch_gain * w_move * abs_vyaw)[:, None]
                q_walk += cc * _SQUAT_DELTA

        # Temporary stance widening during rapid direction/velocity transitions to prevent foot crossover.
        if trans_mag is not None and self.trans_stance_widen > 1e-6:
            w_tr = self.trans_stance_widen * trans_mag
            q_walk[:, 1] += w_tr
            q_walk[:, 7] -= w_tr
            q_walk[:, 5] -= 0.5 * w_tr
            q_walk[:, 11] += 0.5 * w_tr

        if stopping and self.stand_posture_bridge > 1e-6:
            bridge_w = self.stand_posture_bridge * (1.0 - w_move) * np.maximum(0.0, 1.0 - abs_vyaw)
            if float(bridge_w.max()) > 1e-6:
                q_walk = q_walk + bridge_w[:, None] * _STAND_POSTURE_BRIDGE[None, :]

        if float(c.max()) > 1e-4:
            q_walk += (0.65 * c)[:, None] * _SQUAT_DELTA

        q_out = (1.0 - amp)[:, None] * q_base + amp[:, None] * q_walk
        qd_out = (
            (1.0 - amp)[:, None] * dq_base_dt
            + amp[:, None] * (dq_walk * omega[:, None] + 0.65 * dq_base_dt)
            + damp_eff[:, None] * (q_walk - q_base)
        )

        ts = self.pelvis_tilt_scale
        wm0, wf0, wb0, ws0 = float(w_move[0]), float(wf[0]), float(wb[0]), float(ws[0])
        c0, amp0 = float(c[0]), float(amp[0])
        vx0, vyaw0 = float(vx[0]), float(vyaw[0])
        sp0 = float(speed[0])
        p_roll_w = _DEG2RAD * (-3.8 * float(c1[0]) - 1.3 * float(s1[0])) * (wm0 * (wf0 + wb0) + (1.0 - wm0) * 0.7)
        if abs(self.curve_bank_roll_deg) > 1e-6:
            p_roll_w += -self.curve_bank_roll_deg * _DEG2RAD * (vx0 * vyaw0)
        pitch_sp = 0.35 + 0.65 * sp0
        p_pitch_w = _DEG2RAD * (-7.5 * wf0 * pitch_sp - 3.2 * wb0 * pitch_sp + 1.0 * ws0) * wm0
        if abs(self.curve_pitch_deg) > 1e-6:
            p_pitch_w += self.curve_pitch_deg * _DEG2RAD * (wm0 * abs(vyaw0))
        p_pitch_w = (1.0 - c0) * p_pitch_w + c0 * p_pitch_base
        roll0 = ts * amp0 * p_roll_w
        pitch0 = ts * ((1.0 - amp0) * p_pitch_base + amp0 * p_pitch_w)
        return q_out.astype(np.float32), qd_out.astype(np.float32), roll0, pitch0

    def _pose_at(self, phase: float, vx: float, vy: float, vyaw: float, crouch: float) -> np.ndarray:
        """Evaluate a single steady-state 12-DoF leg pose at ``phase`` (helper for tests/inspection)."""
        speed = math.hypot(vx, vy)
        activity = max(speed, 0.6 * abs(float(vyaw)))
        amp = 1.0 if activity > 1e-4 else 0.0
        q, _, _, _ = self._eval_batch(
            np.array([float(phase)]),
            np.array([min(1.0, max(-1.0, float(vx)))]),
            np.array([min(1.0, max(-1.0, float(vy)))]),
            np.array([min(1.0, max(-1.0, float(vyaw)))]),
            np.array([min(1.0, max(0.0, float(crouch)))]),
            np.array([amp]),
            np.array([0.0]),
            np.array([0.0]),
            np.array([0.0]),
        )
        return q[0].astype(np.float64)

    def _advance_cmd_scalar(
        self,
        vx: float,
        vy: float,
        vyaw: float,
        cr: float,
        tgt_vx: float,
        tgt_vy: float,
        tgt_vyaw: float,
        tgt_cr: float,
        a: float,
    ) -> tuple[float, float, float, float]:
        dvx = a * (tgt_vx - vx)
        if self.max_vx_accel > 0.0 or self.max_vx_decel > 0.0 or self.max_vx_stop_decel > 0.0:
            # Separate gentle start/coast-to-stop from crisp active direction reversals
            accelerating = (vx * tgt_vx >= 0.0) and (abs(tgt_vx) > abs(vx))
            reversing = (vx * tgt_vx < 0.0) and (abs(vx) > 0.05)
            if accelerating:
                rate = self.max_vx_accel
            elif reversing:
                rate = self.max_vx_decel
            else:
                rate = self.max_vx_stop_decel if self.max_vx_stop_decel > 0.0 else self.max_vx_decel
            if rate > 0.0:
                lim = rate * self.dt
                if dvx > lim:
                    dvx = lim
                elif dvx < -lim:
                    dvx = -lim
        dvy = a * (tgt_vy - vy)
        if self.max_vy_accel > 0.0 or self.max_vy_rate > 0.0:
            accel_y = (vy * tgt_vy >= 0.0) and (abs(tgt_vy) > abs(vy))
            rate_y = self.max_vy_accel if (accel_y and self.max_vy_accel > 0.0) else self.max_vy_rate
            if rate_y > 0.0:
                lim = rate_y * self.dt
                if dvy > lim:
                    dvy = lim
                elif dvy < -lim:
                    dvy = -lim
        dvyaw = a * (tgt_vyaw - vyaw)
        if self.max_vyaw_rate > 0.0:
            lim = self.max_vyaw_rate * self.dt
            if dvyaw > lim:
                dvyaw = lim
            elif dvyaw < -lim:
                dvyaw = -lim
        dcr = a * (tgt_cr - cr)
        if self.max_crouch_rate > 0.0:
            lim = self.max_crouch_rate * self.dt
            if dcr > lim:
                dcr = lim
            elif dcr < -lim:
                dcr = -lim
        return vx + dvx, vy + dvy, vyaw + dvyaw, cr + dcr

    def _advance_gait_state(
        self,
        phase: float,
        amp: float,
        vx: float,
        vy: float,
        vyaw: float,
        tgt_act: float,
    ) -> tuple[float, float, float, bool]:
        """Advance (phase, gait_amp) by one tick with clean double-support start & step-completing stop."""
        cur_act = max(math.hypot(vx, vy), 0.6 * abs(vyaw))
        stop_catch = 0.22 if self.phase_aware_stop else 0.14
        if tgt_act > 0.05 or cur_act > stop_catch:
            want_walk = True
        elif not self.phase_aware_stop:
            want_walk = False
        elif amp >= 1.0 - 1e-3:
            # Finish the active swing leg into symmetric double support (phase mod pi near pi/2) before settling.
            in_ds = abs((phase % math.pi) - 0.5 * math.pi) <= 0.42
            want_walk = not in_ds
        else:
            want_walk = False

        if want_walk and amp <= 1e-4 and self.phase_aware_stop:
            # Start from nearest grounded double-support phase (zero discontinuity at amp == 0).
            d1 = abs(_wrap_angle(phase - 0.5 * math.pi))
            d2 = abs(_wrap_angle(phase - 1.5 * math.pi))
            phase = 0.5 * math.pi if d1 <= d2 else 1.5 * math.pi

        if want_walk:
            amp = min(1.0, amp + self.dt / self.rise_t)
            freq = self._freq_hz_scalar(vx, vy, vyaw)
            if self.phase_aware_stop and tgt_act <= 0.05 and cur_act <= stop_catch:
                freq = max(freq, self._freq_scale * 1.05)
            phase = (phase + 2.0 * math.pi * freq * self.dt) % (2.0 * math.pi)
        else:
            amp = max(0.0, amp - self.dt / self.fall_t)
            if amp > 1e-3:
                if self.phase_aware_stop:
                    # Gently park phase at nearest symmetric double-support while smoothstep(amp) eases into stand.
                    d1 = abs(_wrap_angle(phase - 0.5 * math.pi))
                    d2 = abs(_wrap_angle(phase - 1.5 * math.pi))
                    p_ds = 0.5 * math.pi if d1 <= d2 else 1.5 * math.pi
                    err = _wrap_angle(p_ds - phase)
                    max_dph = 2.0 * math.pi * (self._freq_scale * 0.85) * self.dt
                    dph = max(-max_dph, min(max_dph, 0.25 * err))
                    phase = (phase + dph) % (2.0 * math.pi)
                    freq = dph / (2.0 * math.pi * self.dt)
                else:
                    freq = self._freq_hz_scalar(vx, vy, vyaw)
                    phase = (phase + 2.0 * math.pi * freq * self.dt) % (2.0 * math.pi)
            else:
                freq = 0.0
        return phase, amp, freq, want_walk

    def _advance_state(
        self,
        vx: float,
        vy: float,
        vyaw: float,
        cr: float,
        phase: float,
        amp: float,
        px: float,
        py: float,
        tgt_vx: float,
        tgt_vy: float,
        tgt_vyaw: float,
        tgt_cr: float,
        a: float,
    ) -> tuple[float, float, float, float, float, float, float, float, float, bool]:
        """Advance commands, two-foot reversal plant gate, and gait (phase, amp) by one tick."""
        nvx, nvy, nvyaw, ncr = self._advance_cmd_scalar(vx, vy, vyaw, cr, tgt_vx, tgt_vy, tgt_vyaw, tgt_cr, a)
        use_rev_gate = self.phase_aware_stop and self.reverse_plant_s > 0.0
        if use_rev_gate:
            in_ds = abs((phase % math.pi) - 0.5 * math.pi) <= 0.35
            # vx reversal across zero: hold at 0 until both feet plant & settle cleanly
            if vx * tgt_vx < -0.02 and (vx * nvx <= 0.0 or abs(nvx) < 0.04):
                nvx = 0.0
                px = max(px, self.reverse_plant_s)
            elif px > 0.0:
                if in_ds or amp < 0.99:
                    px = max(0.0, px - self.dt)
                nvx = 0.0
            elif abs(vx) < 1e-4 and abs(tgt_vx) > 0.15 and amp > 0.25 and not in_ds:
                nvx = 0.0

            # vy reversal across zero: hold at 0 until both feet plant & settle cleanly
            if vy * tgt_vy < -0.02 and (vy * nvy <= 0.0 or abs(nvy) < 0.04):
                nvy = 0.0
                py = max(py, self.reverse_plant_s)
            elif py > 0.0:
                if in_ds or amp < 0.99:
                    py = max(0.0, py - self.dt)
                nvy = 0.0
            elif abs(vy) < 1e-4 and abs(tgt_vy) > 0.15 and amp > 0.25 and not in_ds:
                nvy = 0.0

        in_plant_pause = use_rev_gate and (px > 0.0 or py > 0.0)
        eff_tgt_act = 0.0 if in_plant_pause else max(math.hypot(tgt_vx, tgt_vy), 0.6 * abs(tgt_vyaw))
        nph, namp, freq, want_walk = self._advance_gait_state(phase, amp, nvx, nvy, nvyaw, eff_tgt_act)
        return nvx, nvy, nvyaw, ncr, nph, namp, px, py, freq, want_walk

    def step(
        self,
        vx: float = 0.0,
        vy: float = 0.0,
        vyaw: float = 0.0,
        crouch: float | None = None,
        smooth_alpha: float = 0.2,
        actual_heading: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Advance planner by one 50 Hz tick and return ``(lb_q (10,12), lb_qd (10,12), anchor_R (3,3))``."""
        if self._clip_q is not None and self._clip_qd is not None:
            T = len(self._clip_q)
            offsets = np.arange(LOWER_BODY_FRAMES) * LOWER_BODY_STRIDE
            idx = np.minimum(self._clip_idx + offsets, T - 1)
            lb_q = self._clip_q[idx].astype(np.float32)
            lb_qd = self._clip_qd[idx].astype(np.float32)
            self._clip_idx = min(self._clip_idx + 1, T - 1)
            return lb_q, lb_qd, _euler_xyz_mat(0.0, 0.0, self.heading)

        tgt_vx = self.stick_scale * min(1.0, max(-1.0, float(vx)))
        tgt_vy = self.stick_scale * min(1.0, max(-1.0, float(vy)))
        tgt_vyaw = self.stick_scale * min(1.0, max(-1.0, float(vyaw)))
        tgt_crouch = self.cmd.crouch if crouch is None else min(1.0, max(0.0, float(crouch)))
        a = min(1.0, max(0.0, float(smooth_alpha)))

        (
            self.cmd.vx,
            self.cmd.vy,
            self.cmd.vyaw,
            self.cmd.crouch,
            self.phase,
            self._gait_amp,
            self._pause_x,
            self._pause_y,
            freq0,
            want_walk,
        ) = self._advance_state(
            self.cmd.vx,
            self.cmd.vy,
            self.cmd.vyaw,
            self.cmd.crouch,
            self.phase,
            self._gait_amp,
            self._pause_x,
            self._pause_y,
            tgt_vx,
            tgt_vy,
            tgt_vyaw,
            tgt_crouch,
            a,
        )
        rise_t, fall_t = self.rise_t, self.fall_t
        _, _, eff_vyaw0 = self._effective_cmd_scalar(self.cmd.vx, self.cmd.vy, self.cmd.vyaw)
        self.heading += eff_vyaw0 * self.max_yaw_rate * self.dt
        if actual_heading is not None and self.max_heading_lead > 0.0:
            err = _wrap_angle(self.heading - float(actual_heading))
            if err > self.max_heading_lead:
                self.heading = float(actual_heading) + self.max_heading_lead
            elif err < -self.max_heading_lead:
                self.heading = float(actual_heading) - self.max_heading_lead

        # Fast path when commands and gait envelope are steady across the 0.9 s lookahead horizon.
        steady_cmd = (
            abs(tgt_vx - self.cmd.vx) < 1e-4
            and abs(tgt_vy - self.cmd.vy) < 1e-4
            and abs(tgt_vyaw - self.cmd.vyaw) < 1e-4
            and abs(tgt_crouch - self.cmd.crouch) < 1e-4
            and self._pause_x <= 0.0
            and self._pause_y <= 0.0
        )
        if steady_cmd and self._gait_amp <= 1e-4 and not want_walk:
            if self.cmd.crouch <= 1e-4:
                return self._stand_q.copy(), self._zero_qd.copy(), _euler_xyz_mat(0.0, 0.0, self.heading)
            q_sq = (STANDING_LB_Q + self.cmd.crouch * _SQUAT_DELTA).astype(np.float32)
            pitch0 = self.pelvis_tilt_scale * (12.5 * _DEG2RAD) * self.cmd.crouch
            return np.tile(q_sq, (LOWER_BODY_FRAMES, 1)), self._zero_qd.copy(), _euler_xyz_mat(0.0, pitch0, self.heading)

        if steady_cmd and self._gait_amp >= 1.0 - 1e-4 and want_walk:
            return self._step_steady_walk(freq0)

        has_rate_limit = (
            self.max_vx_accel > 0.0
            or self.max_vx_stop_decel > 0.0
            or self.max_vx_decel > 0.0
            or self.max_vy_accel > 0.0
            or self.max_vy_rate > 0.0
            or self.max_vyaw_rate > 0.0
        )
        if self.use_exact_fd_qd or has_rate_limit or self.phase_aware_stop:
            return self._step_horizon_rollout(tgt_vx, tgt_vy, tgt_vyaw, tgt_crouch, a)

        decay = (1.0 - a) ** self._steps_k if a < 1.0 else np.where(self._steps_k == 0, 1.0, 0.0)
        vx_k = tgt_vx + decay * (self.cmd.vx - tgt_vx)
        vy_k = tgt_vy + decay * (self.cmd.vy - tgt_vy)
        vyaw_k = tgt_vyaw + decay * (self.cmd.vyaw - tgt_vyaw)
        cr_k = tgt_crouch + decay * (self.cmd.crouch - tgt_crouch)

        tau_rate = -math.log(max(1.0 - a, 1e-6)) / self.dt if a < 1.0 else 0.0
        dcr_dt = tau_rate * (tgt_crouch - cr_k)

        if want_walk > 0.5:
            amp_k = np.minimum(1.0, self._gait_amp + self._dt_k * (1.0 / rise_t))
            damp_dt = np.where(amp_k < 1.0 - 1e-6, 1.0 / rise_t, 0.0)
        else:
            amp_k = np.maximum(0.0, self._gait_amp - self._dt_k * (1.0 / fall_t))
            damp_dt = np.where(amp_k > 1e-6, -1.0 / fall_t, 0.0)

        freq_k = self._freq_hz(vx_k, vy_k, vyaw_k)
        omega_k = np.where(amp_k > 1e-3, (2.0 * math.pi) * freq_k, 0.0)
        d_ph = 0.5 * (omega_k[:-1] + omega_k[1:]) * self._dt_step
        ph_k = self._ph_k
        ph_k[0] = self.phase
        np.cumsum(d_ph, out=ph_k[1:])
        ph_k[1:] += self.phase

        trans_k = np.minimum(
            1.0, np.sqrt((tgt_vx - vx_k) ** 2 + (tgt_vy - vy_k) ** 2 + 0.5 * (tgt_vyaw - vyaw_k) ** 2)
        )
        lb_q, lb_qd, roll0, pitch0 = self._eval_batch(
            ph_k, vx_k, vy_k, vyaw_k, cr_k, amp_k, omega_k, damp_dt, dcr_dt, trans_mag=trans_k
        )
        return lb_q, lb_qd, _euler_xyz_mat(roll0, pitch0, self.heading)

    def _step_horizon_rollout(
        self,
        tgt_vx: float,
        tgt_vy: float,
        tgt_vyaw: float,
        tgt_cr: float,
        a: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Roll the rate-limited command trajectory forward 47 steps (0.92 s) and compute exact finite-diff lb_qd."""
        n_fine = (LOWER_BODY_FRAMES - 1) * LOWER_BODY_STRIDE + 2  # 47 ticks: 0..46
        vx_f = np.empty(n_fine, dtype=np.float64)
        vy_f = np.empty(n_fine, dtype=np.float64)
        vyaw_f = np.empty(n_fine, dtype=np.float64)
        cr_f = np.empty(n_fine, dtype=np.float64)
        amp_f = np.empty(n_fine, dtype=np.float64)
        ph_f = np.empty(n_fine, dtype=np.float64)
        tr_f = np.empty(n_fine, dtype=np.float64)

        cvx, cvy, cvyaw, ccr = self.cmd.vx, self.cmd.vy, self.cmd.vyaw, self.cmd.crouch
        camp = self._gait_amp
        cph = self.phase
        cpx, cpy = self._pause_x, self._pause_y
        dt = self.dt

        for i in range(n_fine):
            vx_f[i], vy_f[i], vyaw_f[i], cr_f[i] = cvx, cvy, cvyaw, ccr
            amp_f[i], ph_f[i] = camp, cph
            tr_f[i] = min(1.0, math.sqrt((tgt_vx - cvx) ** 2 + (tgt_vy - cvy) ** 2 + 0.5 * (tgt_vyaw - cvyaw) ** 2))
            if i + 1 < n_fine:
                cvx, cvy, cvyaw, ccr, cph, camp, cpx, cpy, _, _ = self._advance_state(
                    cvx, cvy, cvyaw, ccr, cph, camp, cpx, cpy, tgt_vx, tgt_vy, tgt_vyaw, tgt_cr, a
                )

        zeros = np.zeros(n_fine, dtype=np.float64)
        stopping = max(math.hypot(tgt_vx, tgt_vy), 0.6 * abs(tgt_vyaw)) <= 0.05
        q_fine, _, roll0, pitch0 = self._eval_batch(
            ph_f, vx_f, vy_f, vyaw_f, cr_f, amp_f, zeros, zeros, zeros, trans_mag=tr_f, stopping=stopping
        )
        q_fine64 = q_fine.astype(np.float64)
        idx = np.arange(LOWER_BODY_FRAMES, dtype=np.int64) * LOWER_BODY_STRIDE
        lb_q = q_fine[idx]
        lb_qd = np.empty((LOWER_BODY_FRAMES, NUM_LOWER_JOINTS), dtype=np.float32)
        # Forward diff at k=0, exact central diff at k=1..9 (idx+1 <= 46)
        lb_qd[0] = ((q_fine64[1] - q_fine64[0]) / dt).astype(np.float32)
        lb_qd[1:] = ((q_fine64[idx[1:] + 1] - q_fine64[idx[1:] - 1]) / (2.0 * dt)).astype(np.float32)
        return lb_q, lb_qd, _euler_xyz_mat(roll0, pitch0, self.heading)

    def _step_steady_walk(self, freq0: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fast steady-state walking path matching ``_eval_batch`` identically."""
        omega = 2.0 * math.pi * freq0
        ph = self.phase + omega * self._dt_k
        n = LOWER_BODY_FRAMES
        lb_q, lb_qd, roll0, pitch0 = self._eval_batch(
            ph,
            np.full(n, self.cmd.vx, dtype=np.float64),
            np.full(n, self.cmd.vy, dtype=np.float64),
            np.full(n, self.cmd.vyaw, dtype=np.float64),
            np.full(n, self.cmd.crouch, dtype=np.float64),
            np.ones(n, dtype=np.float64),
            np.full(n, omega, dtype=np.float64),
            np.zeros(n, dtype=np.float64),
            np.zeros(n, dtype=np.float64),
        )
        return lb_q, lb_qd, _euler_xyz_mat(roll0, pitch0, self.heading)


def pack_teleop_3pt_goal(
    vr_pos_anchor: np.ndarray,
    vr_R_anchor: np.ndarray,
    lb_q: np.ndarray,
    lb_qd: np.ndarray,
) -> np.ndarray:
    """Pack anchor-local 3-point VR poses + 10x100ms lower-body targets into the 267D ONNX goal."""
    pos = np.asarray(vr_pos_anchor, dtype=np.float32).reshape(3, 3)
    rot = np.asarray(vr_R_anchor, dtype=np.float32).reshape(3, 3, 3)
    q = np.asarray(lb_q, dtype=np.float32).reshape(LOWER_BODY_FRAMES, NUM_LOWER_JOINTS)
    qd = np.asarray(lb_qd, dtype=np.float32).reshape(LOWER_BODY_FRAMES, NUM_LOWER_JOINTS)
    upper = np.concatenate((pos.ravel(), _rot_to_6d(rot).ravel()))
    lower = np.concatenate((q, qd * LOWER_VEL_SCALE), axis=-1).ravel()
    return np.concatenate((upper, lower)).astype(np.float32)[None]
