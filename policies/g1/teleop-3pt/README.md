# G1 three-point teleoperation actor

The browser showcase runs the three-point export of the dual-encoder G1 baseline, update 28,828. The checkpoint was selected at 1.7502 recorded training hours within a 2.5-hour campaign on one NVIDIA L40S. In three-point mode it completed 118 of 128 BONES validation motions from their reference states, with mean normalized return 0.81748. The [evaluation record](evaluation.json) includes the original archive revision and path.

| Tensor | Shape | Contents |
| --- | --- | --- |
| obs_history | 1 × 10 × 99 | Oldest to newest. Each frame contains joint offsets from nominal, joint rates, pelvis angular velocity, projected gravity, previous raw actions and six relative anchor rotation values. |
| teleop_goal | 1 × 267 | Three pelvis-local positions, followed by three six-value rotations, followed by ten frames of 12 leg positions and 12 scaled velocities. Rotations use the interleaved first two matrix columns. Velocities are multiplied by 0.1. |
| actions | 1 × 29 | Raw normalized actions in Unitree order. Position targets equal the nominal angles plus the per-joint scale times the action. |

The [drive parameters](drive.json) give actuator order, nominal positions, baseline PD gains, armatures, effort limits and the seated-operator start pose. The browser runs the actor at 50 Hz of simulated time and integrates four 5 ms MuJoCo physics steps per policy update. It uses the 29-joint G1 with fixed rubber hands. Reaching changes palm position targets. The RoboCasa recording uses the lab scene and Pico input.

The [ONNX weights](actor.onnx) have SHA-256 `1c7d8a067dd08cde1ba1a8b6ad0ba92a4f0f0fb161149dbfed48e1f87621779b`.

## Full-body replay

The [companion SMPL export](actor_smpl.onnx) uses the 390-value human goal at the same update, 28,828. Its action decoder weights match the teleop export. Use five 78-value frames at offsets −60, −40, −20, 0 and +20 ms. Each contains 24 local XYZ positions and six values encoding the root rotation relative to the playback instant (frame index 3). The last six values of the newest robot observation give the human root relative to the robot. Both exports accept the same observation history and produce the same 29-action interface. The SMPL export has SHA-256 `46bc248db4814aef067a43e38eb2d2ded1bdf9f6db026492205bd1bd2586ce9a`.
