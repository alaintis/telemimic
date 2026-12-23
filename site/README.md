# TeleMimic showcase

[Open the G1 motion lab](https://alaintis.github.io/telemimic/). Press **Start simulator**, then hold W/S to walk, A/D to strafe, Q/E to turn and Z/X to reach with the left/right arm. The on-screen controls support touch, including moving and reaching together. Drag the view to orbit. Pause freezes simulation time and reset restores the standing robot with its arms in the seated-operator pose.

## Run locally

Use Node.js 24, npm and Python 3. Run these commands from this directory.

```sh
npm ci
npm run build
npm start
```

Open <http://127.0.0.1:4173>. The build prepares the released G1 MJCF and copies the actor, robot meshes, Python planner, MuJoCo, ONNX Runtime and renderer into `dist/`. It downloads one NumPy wheel and verifies its digest against the pinned Pyodide package lock. The resulting static site runs from a subdirectory and needs no inference server, headset or GPU compute service. The 3D view requires WebGL 2. The worker runs the original planner with NumPy and single-threaded ONNX inference. Slower devices advance simulated time more slowly.

The planner is adapted from ETH Robotics Club InstantTrack commit `6aaf497cc2b3b43442a8d882c7b232ea37974c89`. The [actor card](../policies/g1/teleop-3pt/README.md) includes the validation result and input schema. The controls use keyboard or touch targets at the three-point policy interface.

Run the browser regression check with the local site running. Install Chromium with `npx playwright install chromium`, then run `npm test`. Set `TELEMIMIC_URL` to exercise a deployed site.

## Update footage or publish

The [side-by-side recording](public/media/sonic-telemimic.mp4) shows the SONIC G1 tracker on the left and TeleMimic’s full-body actor at update 28,828 on the right. Both robots track the same BONES-SEED clips in closed loop from the first reference frame. They share a camera angle and a 25 fps clock in the lab scene. The clips, in playback order, are `dance_hiphop_stick_n_roll_dancehall_R_loop_fast_002__A323_M`, `crouch_ff_loop_225_103__A126` and `jog_forward_start_003__A038`. [Motion data and terms](https://huggingface.co/datasets/bones-studio/seed)

The real G1 section plays recordings from 22 December 2026 under `public/media/g1-*.mp4`. The robot runs the [G1 EDU actor, update 10,659](../policies/g1/edu-010659). The clips keep their original speed and have no sound. Everything except the robot, the operator and the objects they handle is blurred, using masks from SAM 2.1. To replace a clip, keep its file name and 3:4 aspect ratio, and update its poster (`.jpg`) and caption in [index.html](src/index.html).

Pushing site, G1 model or three-point actor changes to `main` rebuilds and deploys through GitHub Pages. Select **GitHub Actions** as the Pages source when configuring a new repository.

## Figures and training data

The site includes vector SVG and PDF figures in [public/figures](public/figures). Rebuild them with `python figures.py` in a Python environment with NumPy, Matplotlib and Pillow. The latent strips in the architecture figure show real outputs of the released encoders, stored in [latents.json](artwork/latents.json). The CSV preserves all 697 logged rows and the original `iteration`, `wall_h`, `wm_loss`, `pi_loss` and `v_loss` columns from the baseline run’s `train_log.csv`. Its archive directory and revision match the [evaluation record](../policies/g1/teleop-3pt/evaluation.json). The training log spans 2.102 recorded hours within the campaign. The vertical marker identifies the selected actor within that run.

## SMPL replays and illustration

**Dance**, **Wave** and **Walk** load the companion SMPL actor from the same selected checkpoint. The robot runs in closed loop while an inset displays the human reference. [Motion source data and regeneration](public/motions/README.md)

The operator-and-kitchen illustration is an original 3D render with three poses captured from the browser actor and the distributed G1 geometry. To regenerate it, start the local site, install the Playwright Chromium browser and run `node artwork/render.mjs` from this directory. It writes [the PNG](artwork/teleoperation.png), which the page does not currently use. Use `node artwork/render.mjs --pathways` to regenerate the G1 portrait for the architecture figure. The human poses in that figure come from the Dance reference. Then rerun `python figures.py` to update the desktop, mobile and PDF layouts.
