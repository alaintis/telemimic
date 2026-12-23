"""G1 EDU motor and sensor model for the zero-added-delay SMPL checkpoint."""
from dataclasses import dataclass, replace
from functools import partial

import mujoco
import torch
from mjlab.actuator.pd_actuator import IdealPdActuator, IdealPdActuatorCfg, pd_torque

from instanttrack.g1 import g1_constants as base
from .plant import CURVES, FAMILY, KD, KP, motor_torque, transmission
from instanttrack.sensing import ImuCfg, JointVelFilterCfg


@dataclass(kw_only=True)
class G1DriveCfg(IdealPdActuatorCfg):
    def build(self, entity, target_ids, target_names):
        return G1Drive(self, entity, target_ids, target_names)


class G1Drive(IdealPdActuator):
    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        if tuple(self._target_names) != tuple(base.G1_JOINT_NAMES):
            raise ValueError(f"G1 EDU actuator order differs from SDK: {self._target_names}")
        self.stiffness[:] = torch.tensor(KP, device=device)
        self.damping[:] = torch.tensor(KD, device=device)
        self.default_stiffness.copy_(self.stiffness)
        self.default_damping.copy_(self.damping)
        c = [CURVES[FAMILY[base.motor_of(n)[2]]] for n in self._target_names]
        self.curves = torch.tensor(c, device=device).T
        self.D, self.inverse = transmission(device)
        self.last_saturated = None

    def compute(self, cmd):
        demand = pd_torque(self.stiffness, self.damping, cmd)
        shaft, self.last_saturated = motor_torque(demand @ self.inverse, cmd.vel @ self.D.T, self.curves)
        return shaft @ self.D


def _spec(curves):
    spec = base.get_spec()
    # The archived URDF names a fixed IMU body. Copy its root-relative mount
    # onto a site on the pelvis so the simulator and imagined sensor see the same transform.
    mount = spec.body("imu_in_pelvis")
    root = spec.body("pelvis")
    assert mount.parent.name == root.name
    root.add_site(name="edu_pelvis_imu", pos=mount.pos, quat=mount.quat)
    for name, kind in (("imu_ang_vel", mujoco.mjtSensor.mjSENS_GYRO), ("imu_lin_acc", mujoco.mjtSensor.mjSENS_ACCELEROMETER)):
        spec.add_sensor(name=name, type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="edu_pelvis_imu")
    if curves:
        for n in base.G1_JOINT_NAMES:
            joint = spec.joint(n)
            joint.armature = base.motor_of(n)[2]
            # Motor clipping and friction are explicit and applied in shaft space.
            joint.actfrclimited = mujoco.mjtLimited.mjLIMITED_FALSE
            joint.damping[:] = 0.
            joint.frictionloss = 0.
    return spec


def _robot_cfg(curves, drive_profile="baseline"):
    cfg = base.get_robot_cfg()
    cfg.spec_fn = partial(_spec, curves)
    if curves:
        drive = G1DriveCfg(target_names_expr=tuple(base.G1_JOINT_NAMES), stiffness=0., damping=0., effort_limit=1e5)
        cfg.articulation = replace(cfg.articulation, actuators=(drive,))
    return cfg


# Step 2a uses the G1 baseline randomization and zero extra command or feedback delay.
SPEC = replace(
    base.SPEC,
    name="g1_edu_zero",
    robot_cfg=partial(_robot_cfg, True),
    sensing=replace(
        base.SPEC.sensing,
        imu=ImuCfg(site="edu_pelvis_imu", mount_body="imu_in_pelvis", lowpass_tau=.010),
        joint_vel_filter=JointVelFilterCfg(tau={".*": .010}),
    ),
)
