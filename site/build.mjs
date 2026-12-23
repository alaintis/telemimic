import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { cp, copyFile, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";

process.chdir(fileURLToPath(new URL(".", import.meta.url)));
const dist = "dist";
await rm(dist, { recursive: true, force: true });
await mkdir(dist, { recursive: true });
await cp("src", dist, { recursive: true });
const bibtex = await readFile("../telemimic.bib", "utf8");
await writeFile(dist + "/telemimic.bib", bibtex);
const homePage = await readFile(dist + "/index.html", "utf8");
const escapedBibtex = bibtex.trimEnd().replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
await writeFile(dist + "/index.html", homePage.replace("<!-- repository-bibtex -->", () => escapedBibtex));
await cp("public", dist, { recursive: true });
await cp("runtime", dist + "/runtime", { recursive: true });
execFileSync("python3", ["scene.py"], { stdio: "inherit" });
const policy = "../policies/g1/teleop-3pt/actor.onnx";
const digest = (bytes) => createHash("sha256").update(bytes).digest("hex");
if (digest(await readFile(policy)) !== "1c7d8a067dd08cde1ba1a8b6ad0ba92a4f0f0fb161149dbfed48e1f87621779b") {
  throw new Error("Unexpected three-point actor checksum.");
}
await copyFile(policy, dist + "/robot/actor.onnx");
const fullBody = "../policies/g1/teleop-3pt/actor_smpl.onnx";
if (digest(await readFile(fullBody)) !== "46bc248db4814aef067a43e38eb2d2ded1bdf9f6db026492205bd1bd2586ce9a") {
  throw new Error("Unexpected companion SMPL actor checksum.");
}
await copyFile(fullBody, dist + "/robot/actor_smpl.onnx");
await copyFile("../policies/g1/teleop-3pt/evaluation.json", dist + "/robot/evaluation.json");
for (const report of ["dual-028828-validation-rerun.json", "sonic-release-eval128.json", "full-bones.json", "full-bones-clips.csv.gz"]) {
  await copyFile("../results/g1/" + report, dist + "/robot/" + report);
}

const vendor = dist + "/vendor/";
await mkdir(vendor, { recursive: true });
for (const [pkg, files] of [
  ["@mujoco/mujoco", ["mujoco.js", "mujoco.wasm"]],
  ["three/build", ["three.module.min.js", "three.core.min.js"]],
  ["onnxruntime-web/dist", ["ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]],
  [
    "pyodide",
    ["pyodide.mjs", "pyodide.asm.js", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"],
  ],
]) {
  for (const file of files) await copyFile("node_modules/" + pkg + "/" + file, vendor + file);
}
const lock = JSON.parse(await readFile(vendor + "pyodide-lock.json"));
const wheel = lock.packages.numpy;
await mkdir(".cache", { recursive: true });
const cached = ".cache/" + wheel.file_name;
let bytes = await readFile(cached).catch(() => null);
if (!bytes || digest(bytes) !== wheel.sha256) {
  const url = "https://cdn.jsdelivr.net/pyodide/v" + lock.info.version + "/full/" + wheel.file_name;
  const response = await fetch(url);
  if (!response.ok) throw new Error("Could not fetch the pinned NumPy wheel: " + response.status);
  bytes = Buffer.from(await response.arrayBuffer());
  if (digest(bytes) !== wheel.sha256) throw new Error("Unexpected NumPy wheel checksum");
  await writeFile(cached, bytes);
}
await writeFile(vendor + wheel.file_name, bytes);
await mkdir(dist + "/licenses", { recursive: true });
for (const [from, to] of [
  ["../LICENSE", "InstantTrack.txt"],
  ["../data/g1_description/LICENSE", "Unitree.txt"],
  ["../THIRD_PARTY_NOTICES.md", "TeleMimic.md"],
  ["node_modules/three/LICENSE", "Three.txt"],
])
  await copyFile(from, dist + "/licenses/" + to);
console.log("Built the standalone TeleMimic site in site/dist");
