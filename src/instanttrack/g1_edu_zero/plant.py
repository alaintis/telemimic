"""G1 EDU motor plant: Unitree torque-speed curves, shaft friction and the ankle/waist differential linkages.
Pure torch (no mjlab), so it is testable on its own. Ported from Alain Tissier's g1_edu (2026-11, g1-edu-eval VM);
see profile.md for sources and assumptions."""
import torch

from instanttrack.g1.drives import ARMATURE_4010, ARMATURE_5020, ARMATURE_7520_14, ARMATURE_7520_22

# (knee speed, zero-torque speed, driving torque, braking torque, dry friction, viscous friction)
# Unitree unitree_actuators.py, rev 4960b84732b0c2ec593dccbfe963fda1bcd7b1e3.
CURVES = {
    "7520-14.3": (22.63, 35.52, 71.0, 83.3, 1.6, .16),
    "7520-22.5": (14.5, 22.7, 111.0, 131.0, 2.4, .24),
    "5020-16": (30.86, 40.13, 24.8, 31.9, .6, .06),
    "4010-25": (15.3, 24.76, 4.8, 8.6, .6, .06),
}
# Published mimic/dance_102 deploy.yaml gain arrays use SDK order (equal to drives.py's baseline gains).
KP = (40.2, 99.1, 40.2, 99.1, 28.5, 28.5) * 2 + (40.2, 28.5, 28.5) + (14.3, 14.3, 14.3, 14.3, 14.3, 16.8, 16.8) * 2
KD = (2.56, 6.31, 2.56, 6.31, 1.81, 1.81) * 2 + (2.56, 1.81, 1.81) + (.907, .907, .907, .907, .907, 1.07, 1.07) * 2
FAMILY = dict(zip(
    (ARMATURE_7520_14, ARMATURE_7520_22, ARMATURE_5020, 2 * ARMATURE_5020, ARMATURE_4010),
    ("7520-14.3", "7520-22.5", "5020-16", "5020-16", "4010-25"), strict=True))
PAIRS = ((4, 5), (10, 11), (14, 13))  # (pitch, roll) joint slots: left ankle, right ankle, waist; never left with right


def transmission(device):
    """m = D q; tau_m = D^-T tau_q. A/B motor columns occupy the pitch/roll slots."""
    D = torch.eye(29, device=device)
    for pitch, roll in PAIRS:
        D[pitch, roll] = D[roll, pitch] = 1.0
        D[roll, roll] = -1.0
    inverse = D.clone()
    for pitch, roll in PAIRS:
        inverse[[pitch, roll]] *= .5
    return D, inverse


def motor_torque(demand, speed, curves):
    """Shaft torque from a torque demand at a motor speed: speed-dependent motoring/braking limit, then friction."""
    x1, x2, y1, y2, fs, fd = curves
    peak = torch.where(speed * demand > 0, y1, y2)
    limit = peak * ((x2 - speed.abs()) / (x2 - x1)).clamp(0., 1.)
    saturated = demand.abs() > limit
    shaft = demand.clamp(-limit, limit) - fs * torch.tanh(speed / .01) - fd * speed
    return shaft, saturated
