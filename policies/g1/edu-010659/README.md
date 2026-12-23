# G1 EDU full-body SMPL checkpoint

The lab G1 actor is update **10,659** of the EDU fine-tuning run, initialized from base update **41,952**. The fine-tuning plant used Unitree torque–speed curves, linked drives, a nominal 10 ms sensor filter and zero added command delay. The archived evaluation completed 120/128 validation motions with a mean normalized return of 0.8442. These scores use the held-out BONES validation panel.

Download `actor.onnx` from this directory for inference. The graph consumes the same five SMPL frames and ten robot observations as the base policy. Use the EDU joint scales, gains, nominal joint positions and sensor conventions when constructing an EDU simulation. The release includes the archived selection record and per-clip evaluation. [Actor interface](interface.json) · [Recorded training parameters](args.json) · [Checkpoint selection](selection.json) · [Validation](validation.json)

The original PyTorch state is `last.pt` in the pinned training archive, SHA-256 `4c187f94aef6e655f32fef72a4c75d4d97b22ac2dd514bb07b21f0e94eb51b41`. Archive access is required for the training state. The from-scratch training recipe in this repository produces the base G1 policy. The local EDU simulation model ports the motor transmission and sensor filters used by the club’s G1 branch. [Training archive](https://huggingface.co/ETHRC/instanttrack-smpl-checkpoints/tree/203573d0604d871c867f1454ff132c72b8096bb1/teleop/g1-edu-zero/step-2a/update-010659) · [EDU plant](https://github.com/ETHRoboticsClub/instantTrack-v1/tree/5ba534454af56c983d933ffae04beb8e383d7dbe/src/instanttrack/g1_edu) · [Evaluation command](https://github.com/ETHRoboticsClub/instantTrack-v1/blob/5ba534454af56c983d933ffae04beb8e383d7dbe/scripts/cloud/g1_dual_checks.sh)

## Evaluate the archived EDU policy

After preparing the paired corpus, fetch the trusted training state using the pinned revision and verify the digest above. The evaluator uses the EDU plant and the same held-out panel.

```bash
hf download ETHRC/instanttrack-smpl-checkpoints teleop/g1-edu-zero/step-2a/update-010659/last.pt \
  --revision 203573d0604d871c867f1454ff132c72b8096bb1 --local-dir checkpoints
mkdir -p runs/edu-eval
python -m instanttrack.evaluate --robot g1_edu_zero --run_dir runs/edu-eval \
  --ckpt checkpoints/teleop/g1-edu-zero/step-2a/update-010659/last.pt \
  --motion_dir motions/splits/g1/eval128 --smpl_dir motions/human \
  --output_json runs/edu-eval/validation.json
```

Training data includes [Motion Data by Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the BONES Motion Capture Dataset License Agreement.
