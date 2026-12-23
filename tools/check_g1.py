"""Check the shipped G1 model and run one 50 Hz actor input on the CPU."""
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree

import mujoco
import numpy as np
import onnxruntime as ort

from instanttrack.g1.drives import G1_JOINT_NAMES

ROOT = Path(__file__).resolve().parents[1]


def main():
    policy = ROOT / "policies/g1"
    manifest = json.loads((policy / "manifest.json").read_text())
    for name, expected in manifest["sha256"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}")
    assets = ROOT / "data/g1_description"
    urdf = ElementTree.parse(assets / "g1_29dof_rev_1_0.urdf")
    moving = {j.get("name") for j in urdf.findall("joint") if j.get("type") != "fixed"}
    if moving != set(G1_JOINT_NAMES):
        raise ValueError("G1 joint names differ from the training URDF")
    model = mujoco.MjModel.from_xml_path(str(assets / "g1_29dof.xml"))
    if [model.joint(j).name for j in range(1, model.njnt)] != G1_JOINT_NAMES:
        raise ValueError("MJCF joint order differs from the action order")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    edu = policy / "edu-010659"
    edu_manifest = json.loads((edu / "interface.json").read_text())
    if edu_manifest["joint_names"] != G1_JOINT_NAMES:
        raise ValueError("EDU actor joint order differs from the G1")
    obs = np.zeros((1, 10, 99), dtype=np.float32)
    goal = np.zeros((1, 5, 78), dtype=np.float32)
    identity = [1, 0, 0, 1, 0, 0]
    obs[..., -6:] = identity
    goal[..., -6:] = identity
    for directory, update, digest in (
        (policy, manifest["update"], manifest["sha256"]["policies/g1/actor.onnx"]),
        (edu, edu_manifest["iteration"], edu_manifest["sha256"]["actor.onnx"]),
    ):
        path = directory / "actor.onnx"
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Actor checksum mismatch for update {update}")
        session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        actions, = session.run(["actions"], {"obs_history": obs, "human_goal": goal.reshape(1, 390)})
        if actions.shape != (1, 29) or not np.isfinite(actions).all():
            raise ValueError(f"Invalid actor output at update {update}")
        print(f"G1 update {update}: robot assets verified, 29 finite CPU actions")


if __name__ == "__main__":
    main()
