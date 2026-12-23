import { motionNames, drawReference } from "./replay.js";

const $ = (id) => document.getElementById(id);
const run = $("run"),
  reset = $("reset"),
  camera = $("camera"),
  canvas = $("canvas");
const keys = [...document.querySelectorAll("[data-key]")];
const motionButtons = [...document.querySelectorAll("[data-motion]")];
let motion = "manual";
const keyboard = new Set(),
  pointers = new Map();
let sim,
  view,
  state = "preview",
  intersecting = true,
  latest,
  raf;
const aliases = { ArrowUp: "w", ArrowDown: "s", ArrowLeft: "a", ArrowRight: "d" };
const keyName = (key) => aliases[key] ?? key.toLowerCase();
const available = () => state === "running";
const msg = (type, payload = {}) => sim?.postMessage({ type, ...payload });

function stateUI(next, note) {
  state = next;
  const labels = {
    preview: "Preview",
    loading: "Loading",
    running: "Live simulation",
    paused: "Paused",
    fallen: "G1 down",
    finished: "Replay complete",
    error: "Load failed",
  };
  $("status").textContent = labels[next];
  $("status").parentElement.classList.toggle("live", available());
  $("guide").textContent =
    next === "preview" || next === "loading"
      ? "Start the simulator, then hold a key or press and hold a control below."
      : "Hold a key or an on-screen control. Combine walking, turning and reaching.";
  const replay = motion !== "manual";
  $("control-heading").textContent = replay ? motionNames[motion] : "Drive the G1";
  $("clip-info").hidden = !replay;
  for (const group of document.querySelectorAll(".control-group")) group.hidden = replay;
  if (replay) $("guide").textContent = "Full-body motion capture replay at 50 Hz.";
  for (const button of motionButtons) {
    button.disabled = next === "loading";
    button.setAttribute("aria-pressed", String(button.dataset.motion === motion));
  }
  run.disabled = next === "loading" || next === "fallen";
  run.textContent = {
    preview: "▶   Start simulator",
    loading: "Loading…",
    running: "Ⅱ   Pause",
    paused: "▶   Resume",
    fallen: "Reset to restart",
    finished: "↻   Replay again",
    error: "↻   Retry",
  }[next];
  reset.disabled = !["running", "paused", "fallen", "finished"].includes(next);
  camera.disabled = reset.disabled;
  keys.forEach((b) => {
    b.disabled = !available() || replay;
  });
  $("notice").textContent = note;
}
function sendInput() {
  const held = new Set([...keyboard, ...pointers.values()]);
  keys.forEach((b) => b.classList.toggle("held", held.has(b.dataset.key)));
  const axis = (a, b) => Number(held.has(a)) - Number(held.has(b));
  msg("command", { value: [axis("w", "s"), axis("a", "d"), axis("q", "e"), +held.has("z"), +held.has("x")] });
}
function release() {
  keyboard.clear();
  pointers.clear();
  sendInput();
}
function pause(note = "Paused. Resume to continue from this pose.") {
  if (!available()) return;
  release();
  msg("pause");
  stateUI("paused", note);
}
function start() {
  release();
  stateUI("running", "Drag the robot view to orbit. Distance is measured from the starting position.");
  msg("start");
}
function failed(text) {
  sim?.terminate();
  sim = undefined;
  release();
  stateUI("error", "The simulator could not start or continue. " + text);
}
function showFrame() {
  raf = null;
  if (!latest) return;
  view.frame(latest);
  $("reference-panel").hidden = !latest.reference;
  if (latest.reference) drawReference($("reference"), latest.reference);
  canvas.hidden = false;
  $("preview").hidden = true;
  $("readout").hidden = false;
  $("clock").textContent = latest.time.toFixed(1) + " s";
  $("distance").textContent = Math.hypot(latest.base[0], latest.base[1]).toFixed(2) + " m";
}
async function launch() {
  stateUI("loading", "Downloading the G1, MuJoCo, NumPy and the policy. First launch takes a moment.");
  try {
    if (!view) view = (await import("./view.js")).createView(canvas);
    sim = new Worker(new URL("./simulation.js", import.meta.url), { type: "module" });
    sim.onerror = (event) => failed(event.message || "This browser could not run the simulation worker.");
    sim.onmessage = ({ data }) => {
      switch (data.type) {
        case "geometry":
          view.geometry(data.meshes);
          break;
        case "progress":
          $("notice").textContent = data.text;
          break;
        case "frame":
          latest = data;
          if (!raf) raf = requestAnimationFrame(showFrame);
          break;
        case "ready":
          if (intersecting && !document.hidden) start();
          else stateUI("paused", "Ready. Resume to operate the G1.");
          break;
        case "reset":
          stateUI("paused", "Reset to the starting pose. Resume when ready.");
          break;
        case "finished":
          stateUI(
            "finished",
            "Reference finished. Replay it, choose another motion, or switch to teleoperation.",
          );
          break;
        case "fallen":
          release();
          stateUI("fallen", "The G1 fell. Reset to return to the starting pose.");
          break;
        case "error":
          failed(data.text);
          break;
      }
    };
    msg("load", { motion });
  } catch (err) {
    failed(err.message);
  }
}
function selectMotion(name) {
  if (state === "loading") return;
  release();
  motion = name;
  if (!sim) {
    launch();
    return;
  }
  stateUI("loading", "Preparing the selected motion…");
  msg("motion", { name });
}
motionButtons.forEach((button) =>
  button.addEventListener("click", () => selectMotion(button.dataset.motion)),
);
run.addEventListener("click", () => {
  if (available()) pause();
  else if (state === "paused") start();
  else if (state === "finished") selectMotion(motion);
  else if (state === "preview" || state === "error") launch();
});
reset.addEventListener("click", () => {
  release();
  msg("reset");
});
camera.addEventListener("click", () => view.camera());
for (const b of keys) {
  function activateKey(e) {
    if (!available() || (e.key !== " " && e.key !== "Enter")) return;
    e.preventDefault();
    if (e.type === "keydown") keyboard.add(b.dataset.key);
    else keyboard.delete(b.dataset.key);
    sendInput();
  }
  b.addEventListener("keydown", activateKey);
  b.addEventListener("keyup", activateKey);
  b.addEventListener("blur", () => {
    if (keyboard.delete(b.dataset.key)) sendInput();
  });
  b.addEventListener("pointerdown", (e) => {
    if (!available()) return;
    e.preventDefault();
    b.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, b.dataset.key);
    sendInput();
  });
  for (const event of ["pointerup", "pointercancel", "lostpointercapture"]) {
    b.addEventListener(event, (e) => {
      if (pointers.delete(e.pointerId)) sendInput();
    });
  }
}
document.addEventListener("keydown", (e) => {
  if (
    motion !== "manual" ||
    !available() ||
    e.altKey ||
    e.ctrlKey ||
    e.metaKey ||
    /^(INPUT|TEXTAREA|VIDEO)$/.test(e.target.tagName)
  )
    return;
  const key = keyName(e.key);
  if (!keys.some((b) => b.dataset.key === key)) return;
  e.preventDefault();
  if (!keyboard.has(key)) {
    keyboard.add(key);
    sendInput();
  }
});
document.addEventListener("keyup", (e) => {
  if (keyboard.delete(keyName(e.key))) sendInput();
});
window.addEventListener("blur", () => pause());
document.addEventListener("visibilitychange", () => {
  if (document.hidden) pause();
});
new IntersectionObserver(([entry]) => {
  intersecting = entry.isIntersecting;
  if (!intersecting) pause("Paused while the lab is off screen. Resume to continue.");
}).observe($("simulator"));
const copyBibtex = $("copy-bibtex");
copyBibtex.hidden = false;
copyBibtex.addEventListener("click", async () => {
  const citation = $("bibtex");
  try {
    await navigator.clipboard.writeText(citation.textContent + "\n");
    $("copy-status").textContent = "Copied.";
  } catch {
    const range = document.createRange();
    range.selectNodeContents(citation);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    $("copy-status").textContent = "Citation selected. Use your device’s copy command.";
  }
});
