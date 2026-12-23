# Live PICO teleoperation in simulation

[deploy_sim.py](../deploy_sim.py) lets an operator control a simulated G1 with their whole body. A PICO headset, controllers and ankle trackers stream the operator’s pose to a PC. The PC runs the [G1 EDU actor, update 10,659](../policies/g1/edu-010659) at 50 Hz and applies its joint targets in MuJoCo.

This release contains the simulator. It does not include the launcher for the physical robot.

## Try it without a headset

A synthetic operator supplies the body stream. Run this from the repository root.

```sh
uv run --no-project --python 3.12 --with numpy --with scipy --with torch --with mujoco --with onnxruntime \
  python deploy_sim.py --fake-pico --start-standing
```

## Use a PICO headset

1. Install the XRoboToolkit PC service and its Python SDK (`xrobotoolkit_sdk`) in the same environment.
2. Run the command above without `--fake-pico` and `--start-standing`.
3. On the PICO, connect to the PC, turn on full-body tracking and press Send.
4. Stand upright and press **A+B+X+Y** to calibrate and start.
5. Release the buttons, then press **A+X** to follow the operator.

Press **A+X** again to hold the current pose. The robot also holds its pose when the PICO stream drops out.

## Options

| Option | Effect |
| --- | --- |
| `--plant` | Motor model: `g1_edu_zero` (default), `g1_edu` or `ideal` |
| `--scene` | MuJoCo scene. The index triggers close Dex3-1 hands if the scene includes them. The released scene has none. |
| `--no-record` | Do not save the run. By default, runs are saved to `~/teleop-runs`. |

## How it fits together

```mermaid
flowchart TD
    P["PICO headset, controllers and ankle trackers"] -->|"Wi-Fi"| S["XRoboToolkit PC service"]
    S --> SDK["XRoboToolkit Python SDK"]
    subgraph SIM["deploy_sim.py on the PC"]
        SDK -->|"24 body joints"| B["Calibrate heading and buffer SMPL poses"]
        SDK -->|"A/B/X/Y + index triggers"| C["Start, follow, hold, and Dex3-1 grasp"]
        B -->|"5 frames × 78 values"| G["Standing or live human goal"]
        C --> G
        G --> A["G1 SMPL actor · ONNX Runtime CPU · 50 Hz"]
        A -->|"29 actions"| T["Default joint angles + scaled actions"]
        C -->|"14 Dex3-1 hand targets"| M["MuJoCo G1 with body + Dex3-1 PD · 4 × 5 ms per tick"]
        T --> M
        M --> O["Robot state and previous action"]
        A -->|"Previous action"| O
        O -->|"10 frames × 99 values"| A
    end
```

## Tests

```sh
PYTHONPATH=src:. uv run --no-project --python 3.12 --with numpy --with scipy --with torch --with mujoco --with onnxruntime \
  python -m unittest discover -s tools/g1_teleop/tests -t .
```
