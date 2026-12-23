"""Reference motion library: retargeted clips resampled to 50 Hz, with FK of tracked bodies."""

from __future__ import annotations

import glob
from dataclasses import dataclass
import os
from typing import Callable

import numpy as np
import torch

from .kinematics import Kinematics
from .robot import MotionArrays, RobotSpec  # noqa: F401
from .rotations import mat_to_6d, mm3, mv3, quat_slerp, quat_to_mat, so3_exp, so3_log, yaw_mat

CONTROL_DT = 0.02
BIN_FRAMES = 50  # 1 s bins for return-based reset sampling


GOAL_Q_OFFSET = 15  # index of the joint positions q(f+1) in the goal vector (first future frame: dp 3, rot 6, v 3, w 3, then q)


GOAL_TYPES = ("full", "sparse", "smpl")


@dataclass(frozen=True)
class SparseGoalAug:
    """Training-time corruption of the sparse (VR) goal, as a headset and hand trackers deliver it. Stateless per
    call (the goal sees frame indices, not environments), so latency is resampled every step (jitter)."""

    pos_noise: float = 0.015
    """Gaussian noise on every head / hand position (m)."""
    rot_noise: float = 0.035
    """Gaussian rotation-vector noise on the head orientation (rad, ~2 deg)."""
    max_delay: int = 3
    """Goal delayed by 0..max_delay control steps (0-60 ms)."""
    drop_prob: float = 0.05
    """Probability per sample and hand that the tracker has lost it: its position is held at an older frame."""
    drop_age: tuple[int, int] = (10, 50)
    """Age of the held hand position (control steps, 0.2-1 s)."""
    scale: float = 0.1
    """Hand offsets from the head scaled by U(1 - scale, 1 + scale) (operator arm length vs. calibration)."""


class MotionLib:
    def __init__(self, files: list[str], kin: Kinematics, device: str, load_motion: Callable[[str], MotionArrays]):
        self.device = device
        self.goal_type = "full"
        self.goal_aug: SparseGoalAug | None = None
        self.goal_yaw_only = False
        self.names = [os.path.splitext(os.path.basename(f))[0] for f in files]
        ps, qs, js = [], [], []
        lens = []
        for f in files:
            p, quat, j, src_fps = load_motion(f)
            p, quat, j = (torch.tensor(x, dtype=torch.float32) for x in (p, quat, j))
            # resample to 50 Hz
            T_src = p.shape[0]
            dur = (T_src - 1) / src_fps
            n = int(np.floor(dur / CONTROL_DT)) + 1
            t = torch.arange(n, dtype=torch.float32) * CONTROL_DT * src_fps
            i0 = torch.clamp(t.floor().long(), max=T_src - 2)
            a = (t - i0.float()).clamp(0, 1)
            p = p[i0] * (1 - a[:, None]) + p[i0 + 1] * a[:, None]
            j = j[i0] * (1 - a[:, None]) + j[i0 + 1] * a[:, None]
            quat = quat_slerp(quat[i0], quat[i0 + 1], a)
            ps.append(p), qs.append(quat), js.append(j)
            lens.append(n)
        self.clip_len = torch.tensor(lens, device=device)
        self.clip_lengths_cpu = lens
        self.clip_starts_cpu = np.cumsum([0] + lens[:-1]).tolist()
        self.clip_start = torch.cumsum(torch.cat((torch.zeros(1, dtype=torch.long), torch.tensor(lens[:-1], dtype=torch.long))), 0).to(device)  # dtype: one clip gives an empty (float) tensor
        self.clip_end = self.clip_start + self.clip_len - 1  # last valid frame (inclusive)
        self.num_frames = int(sum(lens))
        self.clip_id = torch.cat([torch.full((n,), i, dtype=torch.long) for i, n in enumerate(lens)]).to(device)

        root_p, root_R, root_v, root_w, jq, jqd = [], [], [], [], [], []
        for p, quat, j in zip(ps, qs, js):
            R = quat_to_mat(quat)
            v = _gradient(p, CONTROL_DT)
            qd = _gradient(j, CONTROL_DT)
            # angular velocity (world) by central differences of rotations
            w = torch.zeros_like(p)
            w[1:-1] = so3_log(R[2:] @ R[:-2].transpose(-1, -2)) / (2 * CONTROL_DT)
            w[0] = so3_log(R[1] @ R[0].T) / CONTROL_DT
            w[-1] = so3_log(R[-1] @ R[-2].T) / CONTROL_DT
            root_p.append(p), root_R.append(R), root_v.append(v), root_w.append(w), jq.append(j), jqd.append(qd)
        cat = lambda xs: torch.cat(xs).to(device)  # noqa: E731
        self.root_p, self.root_R, self.root_v, self.root_w = cat(root_p), cat(root_R), cat(root_v), cat(root_w)
        self.q, self.qd = cat(jq), cat(jqd)
        with torch.no_grad():
            # Allocate once: concatenating a full corpus of FK chunks otherwise
            # temporarily doubles reference GPU memory during construction.
            B = len(kin.tracked_idx)
            self.body_p = torch.empty((self.num_frames, B, 3), device=device)
            self.body_R = torch.empty((self.num_frames, B, 3, 3), device=device)
            self.body_v = torch.empty_like(self.body_p)
            self.body_w = torch.empty_like(self.body_p)
            for s in range(0, self.num_frames, 65536):
                e = min(s + 65536, self.num_frames)
                out = kin.forward(self.root_p[s:e], self.root_R[s:e], self.root_v[s:e], self.root_w[s:e], self.q[s:e], self.qd[s:e])
                for dest, value in zip((self.body_p, self.body_R, self.body_v, self.body_w), out):
                    dest[s:e].copy_(value)
        # per-frame static goal parts: q, qd, root velocities in the root frame
        Rt = self.root_R.transpose(-1, -2)
        self.root_v_local = (Rt @ self.root_v.unsqueeze(-1)).squeeze(-1)
        self.root_w_local = (Rt @ self.root_w.unsqueeze(-1)).squeeze(-1)
        self.root_gz = self.root_R[:, 2, 2]  # -(projected gravity z) of the reference root: g_b = R^T (0,0,-1)
        # 1 s bins
        bin_clip, bin_start, frame_bin = [], [], []
        for c in range(len(lens)):
            nb = (lens[c] + BIN_FRAMES - 1) // BIN_FRAMES
            frame_bin.append(np.arange(lens[c], dtype=np.int64) // BIN_FRAMES + len(bin_clip))
            bin_clip.extend([c] * nb)
            bin_start.extend(self.clip_starts_cpu[c] + b * BIN_FRAMES for b in range(nb))
        self.bin_clip = torch.tensor(bin_clip, device=device)
        self.bin_start = torch.tensor(bin_start, device=device)
        self.num_bins = len(bin_start)
        self.frame_bin = torch.from_numpy(np.concatenate(frame_bin)).to(device)

    @staticmethod
    def from_dir(path: str, robot: RobotSpec, kin: Kinematics, device: str) -> MotionLib:
        files = sorted(glob.glob(os.path.join(path, robot.motion_glob)))
        loader = robot.load_motion
        if not files and robot.motion_glob != "*.npz":
            files = sorted(glob.glob(os.path.join(path, "*.npz")))
            def loader(filename):
                with np.load(filename, allow_pickle=False) as d:
                    names = list(d["joint_names"].astype(str))
                    order = [names.index(n) for n in robot.joint_names]
                    return d["root_pos"], d["root_quat_wxyz"], d["joint_pos"][:, order], float(d["fps"])
        if not files:
            raise ValueError(f"No {robot.name} motions in {path}")
        return MotionLib(files, kin, device, loader)

    def load_smpl(self, directory: str) -> None:
        from .smpl import load_humans
        self.human_joints, self.human_root_R = load_humans(directory, self.names, self.clip_len.tolist(), self.device)

    def actor_root_R(self, f):
        """Human command orientation for SMPL; robot reference for legacy modes."""
        return self.human_root_R[f] if self.goal_type == "smpl" else self.root_R[f]

    def set_ref_contact(self, feet: list[int], margin: float = 0.015, vmax: float = 0.5, q: float = 0.05) -> None:
        """Speed-branch reference foot contact (num_frames, len(feet)): height below the clip's own floor (the
        q-quantile of that foot's height in the clip) + margin, and horizontal speed below vmax. A fixed 4.5 cm
        threshold misses most stance frames of clips whose retargeted feet sit ~1 cm higher (LAFAN1 subject1:
        floor ~4.5 cm against ~3.5 cm for the others)."""
        z, vh = self.body_p[:, feet, 2], self.body_v[:, feet, :2].norm(dim=-1)
        floor = torch.zeros_like(z)
        for start, length in zip(self.clip_starts_cpu, self.clip_lengths_cpu):
            s = slice(start, start + length)
            floor[s] = z[s].quantile(q, dim=0)
        self.ref_contact = ((z < floor + margin) & (vh < vmax)).float()

    def configure_goal(self, robot: RobotSpec, goal_type: str = "full", yaw_only: bool = False) -> None:
        """Select the goal interface. "full": K future reference frames (SuperMimic). "sparse": what a VR headset and
        two hand trackers give, the head point's pose and both hand positions over the current and K-1 past frames
        (no future), in the current head's heading frame (``goal_sparse``).

        ``yaw_only`` (sparse): the head body's orientation enters the goal, and the observation's reference-relative
        orientation (mdp.MDP.obs), as its heading only. On the V1 the head body is the pelvis, whose pitch and roll a
        headset does not see (a deep bend pitches it 60 deg while the operator's head looks anywhere)."""
        assert goal_type in GOAL_TYPES, goal_type
        assert not yaw_only or goal_type == "sparse", "yaw_only needs the sparse goal"
        self.goal_type = goal_type
        self.goal_yaw_only = yaw_only
        if goal_type == "smpl" and not hasattr(self, "human_root_R"):
            raise ValueError("SMPL goals require load_smpl(directory) before configure_goal")
        if goal_type == "sparse":
            assert robot.teleop_points is not None, f"robot {robot.name} has no teleop_points"
            head, off, lh, rh = robot.teleop_points
            ib = {b: i for i, b in enumerate(robot.tracked_bodies)}
            R = self.body_R[:, ib[head]]
            self.head_R = yaw_mat(R) if yaw_only else R
            self.head_p = self.body_p[:, ib[head]] + mv3(R, torch.tensor(off, dtype=R.dtype, device=R.device))
            self.hand_p = torch.stack((self.body_p[:, ib[lh]], self.body_p[:, ib[rh]]), 1)  # (N, 2, 3)

    def goal_dim(self, K: int) -> int:
        if self.goal_type == "smpl":
            if K != 5:
                raise ValueError("SMPL schema requires five frames at offsets [-3,-2,-1,0,1]")
            return 390
        if self.goal_type == "sparse":
            return K * (3 * 3 + 6) + 2
        return K * (3 + 6 + 3 + 3 + 2 * self.q.shape[-1])

    def future_frames(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Frames f+1..f+K clamped to the clip's last frame, shape (B, K)."""
        end = self.clip_end[self.clip_id[f]]
        fut = f.unsqueeze(-1) + torch.arange(1, K + 1, device=f.device)
        return torch.minimum(fut, end.unsqueeze(-1))

    def past_frames(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Frames f, f-1, .., f-K+1 clamped to the clip's first frame, shape (B, K)."""
        start = self.clip_start[self.clip_id[f]]
        past = f.unsqueeze(-1) - torch.arange(K, device=f.device)
        return torch.maximum(past, start.unsqueeze(-1))

    def goal_sparse(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Sparse goal: per frame (current and K-1 past), head point, left and right hand positions relative to the
        current head point's floor projection, and the head orientation (6D), all in the current head's heading
        frame; heights stay absolute (the operator's height is calibrated to the robot's). Then one validity flag per
        hand (1 = tracked). With ``goal_aug`` set (training), the goal is corrupted as described in SparseGoalAug."""
        aug, B, dev = self.goal_aug, f.shape[0], f.device
        start = self.clip_start[self.clip_id[f]]
        if aug is not None and aug.max_delay > 0:
            f = torch.maximum(f - torch.randint(0, aug.max_delay + 1, (B,), device=dev), start)
        past = self.past_frames(f, K)  # (B,K)
        head_p, head_R, hand_p = self.head_p[past], self.head_R[past], self.hand_p[past]  # (B,K,3) (B,K,3,3) (B,K,2,3)
        valid = torch.ones(B, 2, device=dev)
        if aug is not None:
            if aug.drop_prob > 0:
                drop = torch.rand(B, 2, device=dev) < aug.drop_prob
                age = torch.randint(aug.drop_age[0], aug.drop_age[1] + 1, (B, 2), device=dev)
                held = torch.maximum(f.unsqueeze(-1) - age, start.unsqueeze(-1))  # (B,2) frame each hand is held at
                held_p = torch.stack((self.hand_p[held[:, 0], 0], self.hand_p[held[:, 1], 1]), 1)  # (B,2,3)
                hand_p = torch.where(drop[:, None, :, None], held_p.unsqueeze(1), hand_p)
                valid = (~drop).float()
            if aug.scale > 0:
                s = 1 + aug.scale * (2 * torch.rand(B, 1, 1, 1, device=dev) - 1)
                hand_p = head_p.unsqueeze(-2) + s * (hand_p - head_p.unsqueeze(-2))
            if aug.rot_noise > 0:
                head_R = mm3(head_R, so3_exp(aug.rot_noise * torch.randn(B, K, 3, device=dev)))
            if aug.pos_noise > 0:
                head_p = head_p + aug.pos_noise * torch.randn_like(head_p)
                hand_p = hand_p + aug.pos_noise * torch.randn_like(hand_p)
        return sparse_goal_features(head_p, head_R, hand_p, valid)

    def goal(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Goal features from the reference only: K future frames relative to the current reference frame
        (or the sparse VR goal, after ``configure_goal(robot, "sparse")``)."""
        if self.goal_type == "smpl":
            from .smpl import FRAME_OFFSETS, reference_features
            frames = f[:, None] + torch.tensor(FRAME_OFFSETS, device=f.device)
            frames = torch.maximum(frames, self.clip_start[self.clip_id[f]][:, None])
            frames = torch.minimum(frames, self.clip_end[self.clip_id[f]][:, None])
            return reference_features(self.human_joints[frames], self.human_root_R[frames])
        if self.goal_type == "sparse":
            return self.goal_sparse(f, K)
        fut = self.future_frames(f, K)  # (B,K)
        H = yaw_mat(self.root_R[f])  # (B,3,3)
        Ht = H.transpose(-1, -2).unsqueeze(1)
        dp = mv3(Ht, self.root_p[fut] - self.root_p[f].unsqueeze(1))
        rot = mat_to_6d(mm3(Ht, self.root_R[fut]))
        feats = torch.cat(
            (dp, rot, self.root_v_local[fut], self.root_w_local[fut], self.q[fut], self.qd[fut] * 0.1), -1
        )  # (B,K,15+2J)
        return feats.reshape(f.shape[0], -1)

    def ref_state(self, f: torch.Tensor):
        return self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], self.q[f], self.qd[f]


def sparse_goal_features(head_p: torch.Tensor, head_R: torch.Tensor, hand_p: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """The sparse goal vector from tracked points over K frames, newest first (k = 0 is the current frame), in any
    gravity-aligned world frame (z up; its origin and yaw drop out): head point (B,K,3), head orientation (B,K,3,3),
    left/right hand positions (B,K,2,3) and hand validity (B,2). Per frame: head and both hands relative to the
    current head point's floor projection, rotated into the current head's heading frame (heights stay absolute),
    then the head orientation in that frame (6D); then the two validity flags. ``tools/export_onnx.py --live`` exports
    exactly this function, so the deployed goal is the trained one."""
    B = head_p.shape[0]
    Ht = yaw_mat(head_R[:, 0]).transpose(-1, -2).unsqueeze(1)  # (B,1,3,3), the current (k = 0) head
    origin = head_p[:, 0] * torch.tensor([1.0, 1.0, 0.0], device=head_p.device, dtype=head_p.dtype)  # (B,3)
    pts = torch.cat((head_p.unsqueeze(-2), hand_p), -2) - origin[:, None, None]  # (B,K,3,3)
    pts = mv3(Ht.unsqueeze(2), pts)
    rot = mat_to_6d(mm3(Ht, head_R))  # (B,K,6)
    return torch.cat((torch.cat((pts.flatten(-2), rot), -1).reshape(B, -1), valid), -1)


def _gradient(x: torch.Tensor, dt: float) -> torch.Tensor:
    g = torch.zeros_like(x)
    g[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    g[0] = (x[1] - x[0]) / dt
    g[-1] = (x[-1] - x[-2]) / dt
    return g
