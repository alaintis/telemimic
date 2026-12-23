// Run against a local site build with npm start. Captures actual policy poses for the figure.
import { chromium } from "playwright";
import { readFile, writeFile } from "node:fs/promises";
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_EXECUTABLE || undefined,
  args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
});
try {
  const page = await browser.newPage({ viewport: { width: 2200, height: 900 } });
  page.on("pageerror", (err) => console.error(err));
  await page.route("**/illustration.html", (route) =>
    route.fulfill({
      contentType: "text/html",
      body: '<style>*{margin:0}</style><script type="importmap">{"imports":{"three":"./vendor/three.module.min.js"}}</script><canvas></canvas>',
    }),
  );
  for (const [name, path] of [
    ["diorama.js", "./diorama.js"],
    ["RoundedBoxGeometry.js", "../node_modules/three/examples/jsm/geometries/RoundedBoxGeometry.js"],
  ]) {
    const source = await readFile(new URL(path, import.meta.url), "utf8");
    await page.route("**/" + name, (route) =>
      route.fulfill({ contentType: "text/javascript", body: source }),
    );
  }
  await page.goto("http://127.0.0.1:4173/illustration.html");
  const figures = process.argv.includes("--pathways");
  const output = await page.evaluate(async (figures) => {
    const { render } = await import("./diorama.js");
    let points;
    if (figures) {
      const { makeReplay } = await import("./replay.js");
      const bytes = await (await fetch("./motions/wave.f32")).arrayBuffer();
      const motion = makeReplay(bytes);
      // Pick the recorded frame with the greatest wrist height.
      let max = -Infinity;
      for (let i = 0; i < motion.length; i++) {
        const sample = motion.sample(i + 20).points,
          high = Math.max(sample[20 * 3 + 2], sample[21 * 3 + 2]);
        if (high > max) {
          max = high;
          points = sample;
        }
      }
    }
    const worker = new Worker("./simulation.js", { type: "module" });
    const samples = [],
      times = [0.86, 1.22, 3.7];
    let meshes;
    return await new Promise((resolve, reject) => {
      worker.onerror = (e) => reject(new Error(e.message));
      worker.onmessage = ({ data }) => {
        if (data.type === "geometry") meshes = data.meshes;
        if (data.type === "error") reject(new Error(data.text));
        if (data.type === "ready") worker.postMessage({ type: "start" });
        if (data.type !== "frame") return;
        if (data.time > 0.4 && data.time < 0.45)
          worker.postMessage({ type: "command", value: [0.76, 0, 0, 0, 0] });
        if (data.time > 1.55 && data.time < 1.6)
          worker.postMessage({ type: "command", value: [0, 0, 0, 1, 1] });
        if (data.time < times[samples.length]) return;
        samples.push(data);
        if (samples.length === 3) {
          worker.terminate();
          try {
            resolve(render(meshes, samples, points));
          } catch (e) {
            reject(e);
          }
        }
      };
      worker.postMessage({ type: "load" });
    });
  }, figures);
  const images = figures
    ? Object.entries(output).map(([name, uri]) => ["./" + name + ".png", uri])
    : [["./teleoperation.png", output]];
  for (const [path, uri] of images)
    await writeFile(new URL(path, import.meta.url), Buffer.from(uri.split(",")[1], "base64"));
} finally {
  await browser.close();
}
