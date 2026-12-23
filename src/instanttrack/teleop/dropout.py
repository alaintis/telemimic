"""What live following does when PICO body frames stop arriving."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


class DropoutGuard:
    """What live following does when PICO frames stop: hold, rejoin smoothly, or give up."""

    def __init__(self, hold_s=1.0, blend_s=0.3):
        self.hold_s, self.blend_s = hold_s, blend_s
        self.reset()

    def reset(self):
        self.last_good = None
        self.gap = False
        self.lost = False
        self.blend_start = None

    def update(self, fresh, last_rx, now):
        """Returns (mode, weight, message); mode is follow, hold, lost (once) or paused."""
        if self.lost:
            if not fresh:
                return "paused", 0.0, None
            message = f"PICO back after {now - self.last_good:.2f} s. Press A+X to follow."
            self.reset()
            return "paused", 0.0, message
        if fresh:
            self.last_good = last_rx
            message = None
            if self.gap:
                message = f"PICO dropout ended after {now - self.gap_from:.2f} s. Following again."
                self.gap = False
                self.blend_start = now
            if self.blend_start is None:
                return "follow", 1.0, message
            weight = min((now - self.blend_start) / self.blend_s, 1.0)
            if weight == 1.0:
                self.blend_start = None
            return "follow", weight, message
        message = None
        if not self.gap:
            self.gap = True
            self.blend_start = None
            self.gap_from = self.last_good = last_rx if self.last_good is None else self.last_good
            message = "PICO dropout: holding last pose."
        if now - self.last_good >= self.hold_s:
            self.lost = True
            return "lost", 0.0, f"PICO lost for {self.hold_s:g} s: holding pose, following stopped."
        return "hold", 0.0, message


def blend_to_live(held_goal, held_root, goal, root, weight):
    """Move the policy target from the held pose to the live pose."""
    if weight >= 1.0:
        return goal, root
    keys = Rotation.from_matrix(np.stack((held_root, root)))
    blended_root = Slerp([0.0, 1.0], keys)(weight).as_matrix().astype(root.dtype)
    return held_goal + weight * (goal - held_goal), blended_root
