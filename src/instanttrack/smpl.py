"""Human-only SMPL features shared by training and delayed live playback.

The packet is five received samples. At playback time t (20 ms behind the newest
sample), its offsets are [-60, -40, -20, 0, +20] ms. Root-local joints follow
SONIC; robot retargets never enter these features.
"""
from pathlib import Path

import numpy as np
import torch

from .rotations import mat_to_6d, mm3, quat_slerp, quat_to_mat

FRAME_OFFSETS = (-3, -2, -1, 0, 1)
SCHEMA = "smpl24-local_robot-relative_5x20ms_delay20ms_v1"


def read_human(path):
    """Read NVIDIA's paired human PKL; do not read a robot PKL placeholder.

    NVIDIA stores joints in Z-up already, without global translation. Pose root
    axis-angle is Y-up. Apply the same root conversions as SONIC exactly once.
    """
    import joblib
    from scipy.spatial.transform import Rotation

    if Path(path).suffix == '.npz':
        with np.load(path, allow_pickle=False) as d:
            if str(d['schema']) != 'sonic-human-local-v1':
                raise ValueError(f'{path}: unknown compact human schema')
            local, quat, fps = d['joints_local'], d['root_quat_wxyz'], float(d['fps'])
        if local.shape != (len(quat), 24, 3) or quat.shape != (len(local), 4) or not np.isfinite(local).all() or not np.isfinite(quat).all() or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f'{path}: invalid compact human data')
        return local, quat, fps
    d = joblib.load(path)
    required = {"pose_aa", "smpl_joints", "fps", "original_pose_aa", "original_fps"}
    if not required.issubset(d):
        raise ValueError(f"{path}: expected human SMPL fields {required}")
    joints = np.asarray(d["smpl_joints"], dtype=np.float32)
    poses = np.asarray(d["pose_aa"]).reshape(-1, 24, 3)
    if joints.shape != (len(poses), 24, 3) or not np.isfinite(joints).all() or not np.any(joints):
        raise ValueError(f"{path}: invalid or placeholder human joints")
    root = (Rotation.from_euler("x", 90, degrees=True)
            * Rotation.from_rotvec(poses[:, 0])
            * Rotation.from_quat([.5, .5, .5, .5]).inv())
    local = np.einsum("tji,tkj->tki", root.as_matrix(), joints).astype(np.float32)
    quat = root.as_quat()[:, [3, 0, 1, 2]].astype(np.float32)
    fps = float(d["fps"])
    if fps <= 0 or not np.isfinite(poses).all():
        raise ValueError(f"{path}: invalid poses or rate")
    return local, quat, fps


def load_humans(directory, names, lengths, device, dt=.02):
    positions, rotations = [], []
    for name, n in zip(names, lengths):
        path = Path(directory) / (name + ".pkl")
        if not path.is_file():
            path = Path(directory) / (name + ".npz")
        if not path.is_file():
            raise FileNotFoundError(f"Missing paired human reference: {path}")
        local, quat, fps = read_human(path)
        if len(local) < 2:
            raise ValueError(f"{path}: fewer than two samples")
        # SONIC's exclusive-end resampling omits the final source endpoint.
        # Together with 120 -> 30 Hz decimation, tails can differ by one
        # original interval plus one 50 Hz step. Hold only that short endpoint;
        # never stretch the trajectory or accept a larger duration mismatch.
        duration_error = abs((int(n) - 1) * dt - (len(local) - 1) / fps)
        if duration_error > 1 / 30 + dt + 1e-5:
            raise ValueError(f"{path}: paired duration differs by {duration_error:.3f}s")
        t = torch.arange(int(n), dtype=torch.float32) * dt * fps
        i = t.floor().long().clamp(max=len(local) - 2)
        alpha = (t - i).clamp(0, 1)
        j, q = torch.from_numpy(local), torch.from_numpy(quat)
        positions.append(j[i] + alpha[:, None, None] * (j[i + 1] - j[i]))
        rotations.append(quat_to_mat(quat_slerp(q[i], q[i + 1], alpha)))
    return torch.cat(positions).to(device), torch.cat(rotations).to(device)


def rotation_from_6d(x):
    """Inverse of InstantTrack's interleaved first-two-columns representation."""
    cols = x.reshape(x.shape[:-1] + (3, 2))
    a = torch.nn.functional.normalize(cols[..., 0], dim=-1)
    b = cols[..., 1] - (a * cols[..., 1]).sum(-1, keepdim=True) * a
    b = torch.nn.functional.normalize(b, dim=-1)
    return torch.stack((a, b, torch.cross(a, b, dim=-1)), -1)


def reference_features(joints_local, root_R):
    """Five human frames -> 390 reference-only values, oldest first.

    Rotations are relative to the human root at playback t (index 3). The policy
    composes them with the sensed robot-to-human rotation before encoding.
    """
    delta = mm3(root_R[..., 3:4, :, :].transpose(-1, -2), root_R)
    return torch.cat((joints_local.flatten(-2), mat_to_6d(delta)), -1).flatten(-2)


def actor_features(goal, observation):
    """Express every human root orientation in the sensed robot body frame.

    The final six observation values are R_robot_est.T @ R_human(t). This is
    SONIC release's body-relative convention (v1.1 uses robot heading instead).
    No world-frame yaw or robot reference is needed in the live encoder.
    """
    frames = goal.reshape(goal.shape[:-1] + (5, 78))
    relative = rotation_from_6d(observation[..., -6:]).unsqueeze(-3)
    delta = rotation_from_6d(frames[..., 72:])
    return torch.cat((frames[..., :72], mat_to_6d(mm3(relative, delta))), -1).flatten(-2)


class DelayedHumanBuffer:
    """Timestamped received human frames; never interpolate from unseen samples.

    Policy runs at 50 Hz. Packets may arrive every 20–30 ms. Keep playback one
    frame behind the latest *available* timestamp; under jitter the cursor can
    lag further. Returned features and timestamp define the paired reward time.
    """
    def __init__(self, max_frames=256):
        self.frames = []
        self.max_frames = max_frames

    def push(self, timestamps, joints_local, root_quat_wxyz):
        for t, j, q in zip(timestamps, joints_local, root_quat_wxyz):
            if not self.frames or float(t) > self.frames[-1][0]:
                self.frames.append((float(t), np.asarray(j), np.asarray(q)))
        self.frames = self.frames[-self.max_frames:]

    def sample(self, wall_time, device="cpu"):
        if len(self.frames) < 5:
            raise ValueError("Wait for five human samples before playback")
        times = np.array([x[0] for x in self.frames])
        playback = min(float(wall_time), times[-1]) - .02
        wanted = playback + np.array(FRAME_OFFSETS) * .02
        if wanted[0] < times[0] - 1e-8:
            raise ValueError("Insufficient timestamp history")
        i = np.clip(np.searchsorted(times, wanted, side="right") - 1, 0, len(times) - 2)
        a = torch.tensor(np.clip((wanted - times[i]) / (times[i + 1] - times[i]), 0, 1), dtype=torch.float32, device=device)
        j = torch.tensor(np.stack([x[1] for x in self.frames]), dtype=torch.float32, device=device)
        q = torch.tensor(np.stack([x[2] for x in self.frames]), dtype=torch.float32, device=device)
        local = j[i] + a[:, None, None] * (j[i + 1] - j[i])
        root = quat_to_mat(quat_slerp(q[i], q[i + 1], a))
        return playback, reference_features(local[None], root[None]), root[3]
