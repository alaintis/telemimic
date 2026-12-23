# G1 full-body SMPL policy

The ONNX actor runs at 50 Hz and outputs 29 normalized joint actions in Unitree SDK order. Update 41,952 was selected on the original 128-motion validation panel. The archive’s last update was 48,199. Checkpoint hashes, robot hashes and the private archive location are in [manifest.json](manifest.json).

| Tensor | Shape | Layout |
| --- | --- | --- |
| `obs_history` | `[1, 10, 99]` | Ten robot observations, oldest first. Each contains 29 joint offsets from the nominal pose, 29 joint velocities, body-frame angular velocity, projected gravity, the previous 29 actions, and a 6D reference orientation. |
| `human_goal` | `[1, 390]` | Five 78-value frames, oldest first. Each contains 24 root-local joint positions in metres and a 6D root rotation relative to the human root at playback. Inside the actor, the sensed robot-relative reference orientation brings all five rotations into the robot frame. |
| `actions` | `[1, 29]` | For joint `j`, the PD target in radians is `default_q[j] + scale[j] * action[j]`. The model includes the trained input normalizers. |

For the exact input transforms, joint order, nominal pose and scales, see [SMPL features](../../src/instanttrack/smpl.py), [observations](../../src/instanttrack/mdp.py) and [G1 drives](../../src/instanttrack/g1/drives.py).

To re-export a trusted checkpoint, activate the training environment and run the following command. The exporter compares the ONNX output with the PyTorch actor before writing the file.

```bash
python tools/export_actor.py runs/g1/best.pt runs/g1/actor.onnx
```

The original full PyTorch checkpoint is available to members with access to the pinned archive. Use the hash in the manifest to verify the downloaded file before opening it.

```bash
hf download ETHRC/instanttrack-smpl-checkpoints finished/2026-11-16/g1/best.pt \
  --revision e912d00eea79904befaedf65f46513267f39df94 --local-dir checkpoints
sha256sum checkpoints/finished/2026-11-16/g1/best.pt
```

Training data includes [Motion Data by Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the BONES Motion Capture Dataset License Agreement.
