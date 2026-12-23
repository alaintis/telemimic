# Retargeting BONES-SEED

The G1 policy used the released human SMPL tracks and G1 joint trajectories for the same captures. Reproducing the training inputs only requires the pinned downloads and the pairing code. No local SMPL-to-G1 inverse-kinematics fit was part of that run. [Preparation code](../tools/prepare_full_smpl.py) · [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) · [NVIDIA human tracks](https://huggingface.co/nvidia/GEAR-SONIC/tree/6733128a3d8a523b1418b06bca3cdf61c8b0987f/bones_seed_smpl)

## Generate G1 references from SOMA BVH

The NVIDIA SOMA Retargeter is pinned as a Git submodule. The pin identifies a reproducible version of the published tool. The BONES release supplies the authoritative training CSVs. The exact solver revision and settings used to generate every BONES clip are not recorded in the G1 training archive.

```bash
git submodule update --init retarget/soma-retargeter
cd retarget/soma-retargeter
uv run --frozen python app/bvh_to_csv_converter.py \
  --config assets/default_bvh_to_csv_converter_config.json --viewer null
```

The bundled configuration uses the `unitree_g1` robot, Newton solver and MuJoCo facing convention. It reads sample BVHs under `assets/motions/bvh` and writes one CSV per motion to `assets/motions/test-export`. For your own motions, copy the configuration, set `import_folder` and `export_folder`, then pass that file. Paths are resolved from the retargeter’s working directory. Check frame timing before passing custom CSVs through the BONES converter, which assumes 120 Hz. [Batch configuration](soma-retargeter/documentation/batch-retargeting.md)

## Add another humanoid

Reuse the same human SMPL features for a shared capture. Configure the new robot’s model, source-to-robot body mappings, scaling and IK tasks in the retargeter. Export matching reference trajectories and check joint names, units, rate and duration. On the training side, provide the robot’s model, joint order, drive gains, action scales, nominal pose, tracked body frames and motion loader through the robot specification. Train and evaluate a policy with that robot’s action dimension. This release includes the trained G1 embodiment. [Retargeter documentation](soma-retargeter/README.md) · [Robot specification](../src/instanttrack/robot.py) · [G1 implementation](../src/instanttrack/g1/g1_constants.py)
