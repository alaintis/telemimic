# TeleMimic

**Full-body teleoperation of the Unitree G1, trained in under 2 hours on one GPU.**

[Alain Tissier](https://github.com/alaintis) and [Filip Cybulski](https://github.com/nuevofilipo)

**[Project page](https://alain-tissier.com/telemimic/)** · [Real G1 videos](https://alain-tissier.com/telemimic/#real-g1-video) · [Browser simulator](https://alain-tissier.com/telemimic/#simulator) · [Citation](#citation)

<p align="center">
  <a href="https://alain-tissier.com/telemimic/#real-g1-video"><img src="docs/media/g1-place.webp" width="420" alt="The real G1 places a box on a chair, guided by its operator’s arms"></a>
</p>
<p align="center"><em>Live teleoperation of the real Unitree G1 at normal speed. The background is blurred.</em></p>

## Contents

- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Useful advice](#useful-advice)
- [Released policies](#released-policies)
- [Training](#training)
- [Repository layout](#repository-layout)
- [Acknowledgements and credits](#acknowledgements-and-credits)
- [Citation](#citation)

## How it works

TeleMimic has **two encoders and one shared decoder**. Each encoder accepts a different kind of operator input.

| Encoder | Input | Operator’s equipment |
| --- | --- | --- |
| **1. Full-body** | 24 body joints over five frames | PICO headset, two controllers and ankle trackers, or motion capture |
| **2. Three-point** | Head and hand poses, plus a 0.9-second preview of 12 leg joints from a gait planner | Headset and two controllers. The joystick steers. |

Either encoder produces a 64-value motion latent. The decoder combines it with recent robot state and issues 29 joint targets at 50 Hz. Both encoders and the decoder train together through a learned world model.

![TeleMimic architecture: two encoders, one shared decoder and a learned world model](site/public/figures/architecture.svg)

## Quick start

### Browser simulator

[Open the G1 motion lab](https://alain-tissier.com/telemimic/#simulator). It runs the policy and MuJoCo on your own computer.

| Mode | Encoder | Controls |
| --- | --- | --- |
| **Teleoperate** | Three-point | W/S to walk, A/D to strafe, Q/E to turn, Z/X to reach |
| **Dance · Wave · Walk** | Full-body | Replays a recorded human motion, shown beside the robot |

To run the project page and simulator locally, install Node.js 24 and Python 3, then open <http://127.0.0.1:4173>.

```sh
cd site
npm ci
npm run build
npm start
```

### Full-body teleoperation in MuJoCo

This starts the simulated G1 with a synthetic operator, so you don’t need a headset.

```sh
uv run --no-project --python 3.12 --with numpy --with scipy --with torch --with mujoco --with onnxruntime \
  python deploy_sim.py --fake-pico --start-standing
```

[PICO setup, controls and options](docs/teleoperation.md)

### Check the released policies

This checks the two full-body-only actors and compiles the G1 model on the CPU.

```sh
PYTHONPATH=src uv run --no-project --python 3.12 --with numpy --with mujoco --with onnxruntime python tools/check_g1.py
```

## Useful advice

**Connect the PICO directly to a hotspot on the G1.** When the policy runs on the robot’s onboard computer, let the G1 host the Wi-Fi network itself. Tracking data then goes straight from the headset to the robot, without the building’s Wi-Fi or a router in between. An additional Wi-Fi adapter with an external antenna on the robot can host the hotspot, while the built-in Wi-Fi stays free for SSH.

[Hotspot setup, antenna placement and link test](docs/teleoperation.md#useful-advice)

## Released policies

| Policy | Encoders | Training time | BONES validation | Used for |
| --- | --- | --- | --- | --- |
| [Dual-encoder G1, update 28,828](policies/g1/teleop-3pt) | Full-body and three-point | 1.75 h | 118/128 in three-point mode | Browser simulator, SONIC comparison |
| [G1 EDU, update 10,659](policies/g1/edu-010659) | Full-body | 1.80 h base + 1.13 h fine-tuning | 120/128 | Real G1 videos, `deploy_sim.py` |
| [G1 base, update 41,952](policies/g1) | Full-body | 1.80 h | 120/128 | Starting point for the G1 EDU policy |

Validation counts motions completed in MuJoCo from the reference start. Training times are recorded hours up to the selected checkpoint. The dual-encoder and base runs used one NVIDIA L40S. [Evaluation records](results/g1) · [Training losses](site/public/figures)

## Training

[Data preparation, training and evaluation](docs/training.md) · [Retargeting another robot](retarget)

## Repository layout

| Path | Contents |
| --- | --- |
| [`deploy_sim.py`](deploy_sim.py) | Live full-body teleoperation in simulation |
| [`policies/g1`](policies/g1) | Released ONNX policies and their interfaces |
| [`src/instanttrack`](src/instanttrack) | Training code, robot models and teleoperation modules |
| [`configs`](configs), [`scripts`](scripts), [`tools`](tools) | Training parameters, data preparation, export and tests |
| [`results/g1`](results/g1) | Benchmark and validation records |
| [`data/g1_description`](data/g1_description) | Unitree G1 model |
| [`retarget`](retarget) | Motion retargeting |
| [`site`](site) | Project page, browser simulator and figures |
| [`docs`](docs) | Teleoperation and training guides, README media |

## Acknowledgements and credits

We thank [Tristan Gabl](https://github.com/TristanGabl) and [Benedict Armstrong](https://github.com/benedict-armstrong) for their contributions, and the [ETH Robotics Club (ETHRC)](https://github.com/ETHRoboticsClub) for the infrastructure.

The public replay clips are adapted from the Carnegie Mellon University Motion Capture Database, created with funding from NSF EIA-0196217. [CMU clips and attribution](site/public/motions)

Training data includes [Motion Data by Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the BONES Motion Capture Dataset License Agreement. [Dataset and access terms](https://huggingface.co/datasets/bones-studio/seed)

**SuperMimic** introduced the differentiable world-model method used here. The original work is by Qiayuan Liao, Yiyang Shao, Junfeng Long, Kevin Zakka, Roberto Horowitz, Pieter Abbeel and Koushil Sreenath. [Paper](https://arxiv.org/abs/2610.28480) · [Project](https://supermimic.github.io/)

**InstantTrack** supplies the optimized trainer used by TeleMimic. Credit goes to Huy-Quang-Dao for the original project, Chong Zhang for the independent SuperMimic implementation it builds on, and Fuyi Chen for BlinkMimic contributions. The ETH Robotics Club branch adds the SMPL conditioning and G1 teleop work used here. [BibTeX references](references.bib) · [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack) · [Chong Zhang’s implementation](https://github.com/zita-ch/supermimic_vibed) · [BlinkMimic](https://github.com/fuyichen0725/blinkmimic) · [ETH Robotics Club branch](https://github.com/ETHRoboticsClub/instantTrack-v1)

Unitree provides the G1 description. NVIDIA provides the human SMPL release and SOMA Retargeter. [Code license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Unitree asset license](data/g1_description/LICENSE)

## Citation

```bibtex
@misc{telemimic2026,
  author       = {Tissier, Alain and Cybulski, Filip},
  title        = {{TeleMimic}: Whole-body teleoperation for the {Unitree G1}},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/alaintis/telemimic}
}
```

Also available as [telemimic.bib](telemimic.bib).
