"""Deployed target processing, applied in training (``--target_clip``).

On the V1 every runtime of ETHRC-Humanoid-Controls (SonicRuntime, InstantTrackRuntime) changes a policy's position
targets before the drives see them: each joint's target is saturated at its reference bound (the drives saturate at
the joint stop), and each parallel ankle's (dorsiflexion, inversion) pair is projected onto the set the linkage
reaches. Training without this lets the policy lean on targets past the stops that the robot never applies. The
table is written by ``tools/ankle_reach_grid.py --bundle``: per-joint bounds and the ankle projection sampled on a
regular grid, interpolated bilinearly here.
"""

from __future__ import annotations

import numpy as np
import torch


class DeployTargets:
    def __init__(self, path: str, joint_names: tuple[str, ...], device: str):
        z = np.load(path)
        bounds = dict(zip(z["bound_names"].tolist(), zip(z["bound_lo"], z["bound_hi"])))
        missing = [n for n in joint_names if n not in bounds]
        assert not missing, f"{path}: no target bound for {missing}"
        self.lo = torch.tensor([bounds[n][0] for n in joint_names], dtype=torch.float32, device=device)
        self.hi = torch.tensor([bounds[n][1] for n in joint_names], dtype=torch.float32, device=device)
        axis = z["axis"]
        self.a0, self.da, self.n = float(axis[0]), float(axis[1] - axis[0]), len(axis)
        self.pairs = []
        for side in ("l", "r"):
            c = joint_names.index(f"ankle_dorsiflexion_{side}")
            assert joint_names[c + 1] == f"ankle_inversion_{side}", "ankle pair must be adjacent"
            # a slice, not a list: no host-to-device index copy inside a captured CUDA graph
            self.pairs.append((slice(c, c + 2), torch.tensor(z[side], dtype=torch.float32, device=device)))  # (n, n, 2)

    def _grid(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Bilinear lookup of the (n, n, 2) table at (B, 2) points (clamped to the table)."""
        u = ((x - self.a0) / self.da).clamp(0.0, self.n - 1 - 1e-4)
        i = u.floor().long()
        f = u - i
        i0, i1 = i[:, 0], i[:, 1]
        f0, f1 = f[:, :1], f[:, 1:]
        return ((1 - f0) * (1 - f1) * g[i0, i1] + f0 * (1 - f1) * g[i0 + 1, i1]
                + (1 - f0) * f1 * g[i0, i1 + 1] + f0 * f1 * g[i0 + 1, i1 + 1])  # fmt: skip

    def __call__(self, target: torch.Tensor) -> torch.Tensor:
        """(B, J) commanded targets -> what the deployed runtime sends."""
        out = torch.minimum(torch.maximum(target, self.lo), self.hi)
        for cols, g in self.pairs:
            out[:, cols] = self._grid(g, out[:, cols])
        return out
