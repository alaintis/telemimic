import { motionNames, makeReplay } from "./replay.js";
import loadMuJoCo from "./vendor/mujoco.js";
import * as ort from "./vendor/ort.wasm.min.mjs";
import { loadPyodide } from "./vendor/pyodide.mjs";

const vendor = new URL("./vendor/", import.meta.url).href;
const progress = (text) => postMessage({ type: "progress", text });
let mj, model, data, drive, actor, plan, calibrate, pelvis, joints, velocities;
let smplActor,
  clip,
  clipTick = 0,
  reference;
const replays = new Map();
let history, previous, ids, anchorBodies;
let command = [0, 0, 0, 0, 0],
  running = false,
  timer,
  epoch = 0,
  ready = false;

async function retryLoad(label, load) {
  for (let attempt = 1; ; attempt++) {
    try {
      return await load();
    } catch (error) {
      if (attempt === 3) throw new Error(label + ": " + (error.message || error));
      progress("Retrying " + label + "…");
      await new Promise((resolve) => setTimeout(resolve, attempt * 550));
    }
  }
}

function fetchAsset(path, format) {
  return retryLoad(path, async () => {
    const response = await fetch(new URL(path, import.meta.url));
    if (!response.ok) throw new Error("HTTP " + response.status);
    return response[format]();
  });
}

async function loadRobot() {
  const [engine, manifest, scene] = await Promise.all([
    retryLoad("MuJoCo", () => loadMuJoCo({ locateFile: (file) => vendor + file })),
    fetchAsset("robot/manifest.json", "json"),
    fetchAsset("robot/scene.xml", "text"),
  ]);
  mj = engine;
  drive = manifest;
  const vfs = new mj.MjVFS();
  try {
    for (let i = 0; i < drive.meshes.length; i += 4) {
      const files = drive.meshes.slice(i, i + 4);
      const buffers = await Promise.all(files.map((file) => fetchAsset("robot/" + file, "arrayBuffer")));
      files.forEach((file, index) => vfs.addBuffer(file, new Uint8Array(buffers[index])));
      progress("Loading G1 geometry · " + (i + files.length) + " / " + drive.meshes.length);
    }
    model = mj.MjModel.from_xml_string(scene, vfs);
  } finally {
    vfs.delete();
  }
  data = new mj.MjData(model);
  const id = (kind, name) => mj.mj_name2id(model, mj.mjtObj[kind].value, name);
  const names = drive.joints.map((name) => id("mjOBJ_JOINT", name));
  joints = names.map((j) => model.jnt_qposadr[j]);
  velocities = names.map((j) => model.jnt_dofadr[j]);
  pelvis = id("mjOBJ_BODY", "pelvis");
  anchorBodies = ["torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link"].map((n) =>
    id("mjOBJ_BODY", n),
  );
  const meshes = [];
  ids = [];
  for (let i = 0; i < model.ngeom; i++) {
    if (model.geom_group[i] !== 1 || model.geom_dataid[i] < 0) continue;
    const mesh = model.geom_dataid[i];
    const v = model.mesh_vertadr[mesh] * 3,
      f = model.mesh_faceadr[mesh] * 3;
    ids.push(i);
    meshes.push({
      vertices: new Float32Array(model.mesh_vert.subarray(v, v + model.mesh_vertnum[mesh] * 3)),
      faces: new Uint32Array(model.mesh_face.subarray(f, f + model.mesh_facenum[mesh] * 3)),
      color: model.geom_rgba[i * 4],
    });
  }
  postMessage(
    { type: "geometry", meshes },
    meshes.flatMap((m) => [m.vertices.buffer, m.faces.buffer]),
  );
}

async function loadPlanner() {
  const py = await retryLoad("planner runtime", () => loadPyodide({ indexURL: vendor }));
  await retryLoad("NumPy", async () => {
    await py.loadPackage("numpy");
    // Pyodide can log a failed wheel download without rejecting loadPackage().
    py.pyimport("numpy").destroy();
  });
  for (const file of ["gait.py", "controller.py"]) {
    py.runPython(await fetchAsset("runtime/" + file, "text"));
  }
  plan = py.globals.get("control_goal");
  calibrate = py.globals.get("calibrate");
}

async function loadActor() {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = vendor;
  const bytes = await fetchAsset("robot/actor.onnx", "arrayBuffer");
  actor = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
}

async function chooseMotion(name) {
  stop();
  if (name === "manual") {
    clip = null;
  } else {
    if (!Object.hasOwn(motionNames, name)) throw new Error("Unknown motion.");
    progress("Loading the full-body SMPL actor and " + motionNames[name] + " reference…");
    if (!smplActor) {
      const bytes = await fetchAsset("robot/actor_smpl.onnx", "arrayBuffer");
      smplActor = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
    }
    if (!replays.has(name))
      replays.set(name, makeReplay(await fetchAsset("motions/" + name + ".f32", "arrayBuffer")));
    clip = replays.get(name);
  }
  reset();
}

function emitFrame() {
  const frames = new Float32Array(ids.length * 12);
  const xyz = data.geom_xpos,
    rotations = data.geom_xmat;
  ids.forEach((id, i) => {
    frames.set(xyz.subarray(id * 3, id * 3 + 3), i * 12);
    frames.set(rotations.subarray(id * 9, id * 9 + 9), i * 12 + 3);
  });
  postMessage(
    {
      type: "frame",
      reference: reference?.points,
      referenceTime: reference?.time,
      frames,
      time: data.time,
      base: Array.from(data.qpos.subarray(0, 3)),
      heading: Math.atan2(data.xmat[pelvis * 9 + 3], data.xmat[pelvis * 9]),
      palms: anchorBodies.slice(1).map((id) => Array.from(data.xpos.subarray(id * 3, id * 3 + 3))),
    },
    [frames.buffer],
  );
}

function reset() {
  stop();
  mj.mj_resetData(model, data);
  data.qpos[2] = 0.76;
  clipTick = 0;
  reference = clip?.sample(0);
  const startPose = clip ? drive.q0 : drive.start;
  joints.forEach((address, i) => {
    data.qpos[address] = startPose[i];
  });
  data.ctrl.set(startPose);
  mj.mj_forward(model, data);
  const pos = [],
    rot = [];
  // The reset pelvis has identity orientation. Compute the three targets by FK in its frame.
  for (const [index, body] of anchorBodies.entries()) {
    const r = data.xmat.subarray(9 * body, 9 * body + 9);
    rot.push(...r);
    for (let axis = 0; axis < 3; axis++) {
      const offset = index === 0 ? r[axis * 3 + 2] * 0.4 : r[axis * 3] * 0.1;
      pos.push(data.xpos[body * 3 + axis] - data.xpos[pelvis * 3 + axis] + offset);
    }
  }
  calibrate(pos, rot);
  previous = new Float32Array(29);
  history = null;
  emitFrame();
}

function teleopTargets(heading) {
  const packed = plan(...command, heading);
  const buffer = packed.getBuffer("f32");
  const goal = buffer.data.slice(0, 267),
    target = buffer.data.slice(267);
  buffer.release();
  packed.destroy();
  return { goal, target };
}

async function step(version) {
  const r = data.xmat.subarray(pelvis * 9, pelvis * 9 + 9);
  reference = clip?.sample(clipTick);
  const { goal, target } = reference || teleopTargets(Math.atan2(r[3], r[0]));
  const obs = new Float32Array(99);
  for (let j = 0; j < 29; j++) {
    obs[j] = data.qpos[joints[j]] - drive.q0[j];
    obs[j + 29] = data.qvel[velocities[j]];
  }
  for (let j = 0; j < 3; j++) {
    obs[58 + j] = data.qvel[3 + j];
    obs[61 + j] = -r[6 + j];
    for (let k = 0; k < 2; k++) {
      obs[93 + j * 2 + k] = r[j] * target[k] + r[j + 3] * target[3 + k] + r[j + 6] * target[6 + k];
    }
  }
  obs.set(previous, 64);
  if (!history) {
    history = new Float32Array(990);
    for (let i = 0; i < 10; i++) history.set(obs, i * 99);
  } else {
    history.copyWithin(0, 99);
    history.set(obs, 891);
  }
  const output = await (clip ? smplActor : actor).run({
    obs_history: new ort.Tensor("float32", history, [1, 10, 99]),
    [clip ? "human_goal" : "teleop_goal"]: new ort.Tensor("float32", goal, [1, goal.length]),
  });
  if (version !== epoch) return;
  previous = output.actions.data;
  if (!previous.every(Number.isFinite)) throw new Error("The policy returned an invalid action.");
  for (let i = 0; i < 29; i++) data.ctrl[i] = drive.q0[i] + drive.scale[i] * previous[i];
  for (let i = 0; i < 4; i++) mj.mj_step(model, data);
  emitFrame();
  if (!Number.isFinite(data.qpos[2]) || data.qpos[2] < 0.38) {
    stop();
    postMessage({ type: "fallen" });
  } else if (clip && ++clipTick >= clip.length + 20) {
    stop();
    postMessage({ type: "finished" });
  }
}

function stop() {
  running = false;
  epoch++;
  clearTimeout(timer);
  command.fill(0);
}

function start() {
  if (running) return;
  running = true;
  const version = ++epoch;
  let next = performance.now();
  async function tick() {
    if (!running || version !== epoch) return;
    try {
      await step(version);
      if (!running || version !== epoch) return;
      next = Math.max(performance.now(), next + 20);
      timer = setTimeout(tick, next - performance.now());
    } catch (err) {
      fail(err);
    }
  }
  tick();
}

function fail(err) {
  stop();
  postMessage({ type: "error", text: String(err?.message ?? err) });
}

self.onmessage = async ({ data: msg }) => {
  try {
    if (msg.type === "load") {
      progress("Loading physics, gait planner and policy…");
      await Promise.all([loadRobot(), loadPlanner(), loadActor()]);
      if (msg.motion && msg.motion !== "manual") await chooseMotion(msg.motion);
      else reset();
      ready = true;
      postMessage({ type: "ready" });
    } else if (ready) {
      if (msg.type === "motion") {
        await chooseMotion(msg.name);
        postMessage({ type: "ready" });
      }
      if (msg.type === "command") command = msg.value;
      if (msg.type === "start") start();
      if (msg.type === "pause") stop();
      if (msg.type === "reset") {
        reset();
        postMessage({ type: "reset" });
      }
    }
  } catch (err) {
    fail(err);
  }
};
