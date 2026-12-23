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

## Useful advice

### Connect the PICO directly to a hotspot on the G1

When you run the policy on the robot’s onboard computer, let the G1 host its own Wi-Fi hotspot and connect the PICO to it. Tracking data then goes straight from the headset to the robot. It doesn’t depend on the building’s Wi-Fi, and no router or extra PC sits in between.

```mermaid
flowchart LR
    P["PICO headset"] -->|"G1 hotspot"| W["Wi-Fi adapter and antenna on the G1"]
    W --> O["Onboard computer: XRoboToolkit service and policy"]
```

**Add a second Wi-Fi adapter.** A USB adapter with an external antenna can host the hotspot while the built-in Wi-Fi stays free for SSH and internet access.

- Choose an adapter whose Linux driver supports access point mode. `iw list` shows `AP` under “Supported interface modes”.
- Prefer 5 GHz. The 2.4 GHz band is often crowded, and Bluetooth uses it too.
- Mount the antenna high and away from metal parts, so the robot’s body doesn’t block the signal. Secure the cable clear of every moving joint.

**Set up the hotspot** on an onboard computer that uses NetworkManager. Replace `wlan1` with the name of the new adapter.

```sh
nmcli device status
sudo nmcli device wifi hotspot ifname wlan1 con-name g1-teleop ssid g1-teleop band a
sudo nmcli connection modify g1-teleop connection.autoconnect yes
nmcli device wifi show-password ifname wlan1
ip -4 addr show wlan1
```

The second command creates the hotspot with a random password, and the third starts it again after every reboot. The last two show the password and the robot’s address. Connect the PICO to the hotspot, then enter that address as the PC service address in XRoboToolkit.

If the hotspot doesn’t start on 5 GHz, check that the adapter’s Wi-Fi country setting is correct and allows it, or use `band bg` for 2.4 GHz.

**Test the link before you follow live motion.** Keep the robot supported, walk through the whole area you plan to use and turn your back to the robot. If tracking drops out, move the antenna or stay closer.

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
