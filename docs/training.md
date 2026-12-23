# G1 data, training and full-body evaluation

Run the commands below from the repository root.

## From BONES motion to training targets

Each accepted motion contributes two time-aligned tracks with the same clip ID.

```mermaid
flowchart LR
    Capture[BONES-SEED motion] --> Human[NVIDIA SMPL release]
    Capture --> Robot[BONES G1 retarget]
    Human --> Encoder[Human encoder]
    Encoder --> Actor[64D latent and robot history]
    Actor --> Actions[29 joint actions]
    Robot --> Reward[Reference pose, reward and resets]
    Actions --> Sim[MuJoCo and learned world model]
    Sim --> Reward
```

1. **Human input.** The training run used NVIDIA’s published SMPL tracks. The preparation code converts root orientation to Z-up, expresses the 24 joints in the root frame, and keeps timestamps and original frame counts. The five actor frames span −60 to +20 ms around playback. [Human source](https://huggingface.co/nvidia/GEAR-SONIC/tree/6733128a3d8a523b1418b06bca3cdf61c8b0987f/bones_seed_smpl) · [Feature builder](../src/instanttrack/smpl.py)
2. **G1 reference.** The run used the released 120 Hz G1 CSVs. Joint names determine column order. Root translation changes from centimetres to metres, joint angles from degrees to radians, and extrinsic XYZ root angles to WXYZ quaternions. The training loader resamples to 50 Hz. NVIDIA’s SOMA Retargeter produces robot trajectories from SOMA BVH. Instructions for rerunning it and adding another robot are in the [retargeting guide](../retarget/README.md). [G1 source](https://huggingface.co/datasets/bones-studio/seed/tree/2f59b2077b9da34dd4e43618e705c7cb962c9a66) · [Conversion and pairing](../tools/prepare_full_smpl.py)
3. **Pairing and learning.** Match the clip IDs, check original frame counts and duration, and split by performer so mirrored takes stay together. The actor learns from human goals and robot observations. Robot reference trajectories supply reset states, rewards and training feedback.

## Prepare data and train

Use Linux, Python 3.10 and an NVIDIA training GPU. The recorded campaign used an L40S, 2,048 parallel environments, BF16 model updates and memory-bounded training shards. Run the commands below from the repo root. Provide a Hugging Face read token in `HF_TOKEN` after accepting the BONES-SEED access terms.

```bash
uv sync --frozen --python 3.10
source .venv/bin/activate
scripts/prepare_g1.sh motions
python tools/full_smpl_campaign.py --data motions --run runs/g1 --hours 3
```

Preparation streams the pinned archives and retains compact per-clip files, the excluded-clip reasons, splits and the 128-motion validation panel. The coordinator cycles through training shards, restores learning state between shards, and evaluates snapshots on the validation panel. It writes the best validation snapshot to `runs/g1/best.pt` and the latest training state to `runs/g1/last.pt`. Reuse the same run directory to continue. The example’s three-hour wall-clock budget is adjustable. The recovered checkpoint parameters are in [configs/g1_smpl.json](../configs/g1_smpl.json).

```bash
python -m instanttrack.evaluate --robot g1 --run_dir runs/g1 --ckpt runs/g1/best.pt \
  --motion_dir motions/splits/g1/eval128 --smpl_dir motions/human \
  --output_json runs/g1/validation.json
python tools/export_actor.py runs/g1/best.pt runs/g1/actor.onnx
```

## Recorded G1 results

The accepted corpus contained 101,931 training clips (205.68 hours, including mirrors), 12,195 validation clips and 17,292 test clips. The historical run visited 98.24% of training clips before it stopped. The base checkpoint below was selected after 1.804 hours of recorded training.

| Original MuJoCo evaluation | Completed | Mean normalized return |
| --- | ---: | ---: |
| BONES validation, reference start | 120 / 128 | 0.8437 |
| BONES held-out test panel, reference start | 247 / 256 | 0.8689 |
| Same BONES test panel, standing start | 229 / 256 | 0.8009 |
| LAFAN1 transfer, 40 clips | 25 / 40 | 0.5244 |

Completion means reaching the end of the reference clip without a tracking termination. The test panel samples 256 of the held-out clips. These are simulation results for the full-body SMPL policy. Independent joystick and upper-body control is outside this checkpoint’s interface. G1 hardware trials have also shown forward stepping on a standing command. [G1 standing issue](https://github.com/ETHRoboticsClub/instantTrack-v1/issues/15) · [Evaluation records](../results/g1)
