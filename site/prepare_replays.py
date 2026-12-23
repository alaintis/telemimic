"""Convert CMU Acclaim samples to 50 Hz, root-local SMPL-layout points for the browser.
Usage: python prepare_replays.py DIR_WITH_ASF_AND_AMC
"""

import argparse
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

OUT = Path(__file__).resolve().parent / "public/motions"
# Input is Y-up, +Z forward, +X anatomical left. Output is Z-up, +X forward.
BASIS = np.eye(3)[[2, 0, 1]]
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
# Lengths of the 24-joint neutral SONIC skeleton used by the actor.
LENGTHS = [
    0.0,
    0.11254835,
    0.12349585,
    0.11334157,
    0.38279765,
    0.36545436,
    0.13232468,
    0.40664631,
    0.41151274,
    0.06054846,
    0.13990013,
    0.13813496,
    0.16860505,
    0.09704229,
    0.09781296,
    0.16367356,
    0.13337734,
    0.11639395,
    0.26755724,
    0.2748714,
    0.2530665,
    0.24977925,
    0.10475286,
    0.10412013,
]
JOINTS = [
    "root",
    "lhipjoint",
    "rhipjoint",
    "lowerback",
    "lfemur",
    "rfemur",
    "upperback",
    "ltibia",
    "rtibia",
    "thorax",
    "lfoot",
    "rfoot",
    "lowerneck",
    "lcollar",
    "rcollar",
    "upperneck",
    "lclavicle",
    "rclavicle",
    "lhumerus",
    "rhumerus",
    "lradius",
    "rradius",
    "lthumb",
    "rthumb",
]
# SONIC's FK convention fixes the unrotated pelvis at this training rest point.
PELVIS = np.array([0.00312326, -0.35140747, 0.01203655])
CLIPS = [("dance", "60_02", 60, 0, 7), ("wave", "13_26", 120, 0, 7), ("walk", "05_01", 120, 0, 5)]


def skeleton(path):
    text = path.read_text()
    units = float(re.search(r"length\s+(\S+)", text.split(":units")[1].split(":documentation")[0])[1])
    defs, hierarchy = text.split(":bonedata")[1].split(":hierarchy")
    bones = {}
    for section in re.findall(r"\bbegin\b(.*?)\bend\b", defs, re.S):
        rows = {words[0]: words[1:] for line in section.splitlines() if (words := line.split())}
        name = rows["name"][0]
        axis = Rotation.from_euler("xyz", np.array(rows["axis"][:3], float), degrees=True).as_matrix()
        rest = np.array(rows["direction"], float) * float(rows["length"][0]) * 0.0254 / units
        bones[name] = (axis, rest, rows.get("dof", []))
    parents = {}
    for line in hierarchy.splitlines():
        words = line.split()
        if len(words) > 1:
            parents.update({child: words[0] for child in words[1:]})
    return bones, parents


def read_amc(path):
    rows = {}
    frames = 0
    for line in path.read_text().splitlines():
        w = line.split()
        if not w or w[0][0] in "#:":
            continue
        if w[0].isdigit():
            frames += 1
        else:
            rows.setdefault(w[0], []).append([float(x) for x in w[1:]])
    if any(len(v) != frames for v in rows.values()):
        raise ValueError("Incomplete AMC frame")
    return {k: np.array(v) for k, v in rows.items()}


def convert(directory, name, source, fps, start, duration):
    bones, parents = skeleton(directory / (source[:2] + ".asf"))
    motion = read_amc(directory / (source + ".amc"))
    roots = Rotation.from_euler("xyz", motion["root"][:, 3:], degrees=True).as_matrix()
    positions = {"root": np.zeros((len(roots), 3))}
    rotations = {"root": roots}
    for child, parent in parents.items():
        axis, rest, dof = bones[child]
        angles = np.zeros((len(roots), 3))
        for i, channel in enumerate(dof):
            angles[:, "xyz".index(channel[1])] = motion[child][:, i]
        relative = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
        rotations[child] = rotations[parent] @ axis @ relative @ axis.T
        positions[child] = positions[parent] + np.einsum("nij,j->ni", rotations[child], rest)
    for side in "lr":
        positions[side + "collar"] = 0.68 * positions["thorax"] + 0.32 * positions[side + "clavicle"]
    xyz = np.stack([positions[n] for n in JOINTS], axis=1) @ BASIS.T
    root = BASIS @ roots @ BASIS.T
    heading = np.arctan2(root[int(start * fps), 1, 0], root[int(start * fps), 0, 0])
    align = Rotation.from_euler("z", -heading).as_matrix()
    root = align @ root
    xyz = xyz @ align.T
    # Preserve captured directions, retarget bone lengths onto the training skeleton.
    points = np.empty_like(xyz)
    points[:, 0] = PELVIS
    for j, parent in enumerate(PARENTS[1:], 1):
        bone = xyz[:, j] - xyz[:, parent]
        points[:, j] = points[:, parent] + LENGTHS[j] * bone / np.maximum(
            np.linalg.norm(bone, axis=1, keepdims=True), 1e-8
        )
    t = np.arange(len(root)) / fps
    out = np.arange(start, min(t[-1], start + duration), 1 / 50)
    world = np.stack([np.interp(out, t, c) for c in points.reshape(len(t), -1).T], axis=-1).reshape(
        -1, 24, 3
    )
    rot = Slerp(t, Rotation.from_matrix(root))(out).as_matrix()
    local = world @ rot
    packed = np.column_stack([local.reshape(len(out), 72), rot.reshape(len(out), 9)]).astype("<f4")
    if not np.isfinite(packed).all():
        raise ValueError("Nonfinite motion")
    packed.tofile(OUT / (name + ".f32"))
    print(f"{name}: {source}, {len(out)} frames, {len(out) / 50:.2f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for clip in CLIPS:
        convert(args.directory, *clip)
