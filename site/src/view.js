import * as T from "./vendor/three.module.min.js";

export function createView(canvas) {
  const renderer = new T.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: false,
    powerPreference: "low-power",
  });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.6));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFSoftShadowMap;
  const scene = new T.Scene();
  scene.background = new T.Color(0xd1dbd0);
  scene.fog = new T.FogExp2(0xd1dbd0, 0.095);
  const camera = new T.PerspectiveCamera(31, 1, 0.025, 70);
  camera.up.set(0, 0, 1);
  const sky = new T.HemisphereLight(0xf6f9ee, 0xa6b7aa, 2.0);
  sky.position.set(0, 0, 8);
  scene.add(sky);
  const sun = new T.DirectionalLight(0xffefd9, 3.15);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  Object.assign(sun.shadow.camera, { left: -2.4, right: 2.4, top: 2.4, bottom: -2.4, near: 0.1, far: 14 });
  sun.shadow.normalBias = 0.008;
  sun.shadow.bias = -0.0003;
  scene.add(sun, sun.target);
  const floor = new T.Mesh(
    new T.PlaneGeometry(110, 110),
    new T.MeshStandardMaterial({ color: 0x99ac9d, roughness: 0.94 }),
  );
  floor.receiveShadow = true;
  scene.add(floor);
  const grid = new T.GridHelper(100, 100, 0x6d897b, 0x8ba396);
  grid.rotation.x = Math.PI / 2;
  grid.position.z = 0.001;
  grid.material.transparent = true;
  grid.material.opacity = 0.64;
  scene.add(grid);
  // Survey marks at one-metre intervals give walking and turns a fixed scale.
  const marks = new T.BufferGeometry(),
    points = [];
  for (let x = -14; x <= 14; x++) {
    for (let y = -8; y <= 8; y++) {
      points.push(x - 0.055, y, 0.002, x + 0.055, y, 0.002, x, y - 0.055, 0.002, x, y + 0.055, 0.002);
    }
  }
  marks.setAttribute("position", new T.Float32BufferAttribute(points, 3));
  scene.add(new T.LineSegments(marks, new T.LineBasicMaterial({ color: 0x627e6b })));
  const stripe = new T.MeshBasicMaterial({ color: 0xf8ecc3, polygonOffset: true, polygonOffsetFactor: -1 });
  function paint(x, y, width, depth) {
    const line = new T.Mesh(new T.PlaneGeometry(width, depth), stripe);
    line.position.set(x, y, 0.003);
    scene.add(line);
  }
  for (let x = -12; x < 15; x++) {
    for (const y of [-0.95, 0.95]) paint(x, y, 0.5, 0.024);
  }
  const robots = [];
  const scaleColor = (value) => (value > 0.55 ? 0xb7bfbe : value < 0.12 ? 0x111e22 : 0x283433);
  let angle = -0.79,
    height = 0.27,
    radius = 2.75;
  let base = [0, 0, 0.76],
    cameraIndex = 0,
    drag = null;
  const presets = [
    [-0.79, 0.27, 2.75],
    [Math.PI / 2, 0.16, 2.9],
    [2.55, 0.38, 3.15],
  ];
  const orientation = new T.Matrix4();
  function draw() {
    const x = base[0],
      y = base[1],
      z = base[2] - 0.08;
    camera.position.set(
      x + radius * Math.cos(height) * Math.cos(angle),
      y + radius * Math.cos(height) * Math.sin(angle),
      z + radius * Math.sin(height),
    );
    camera.lookAt(x, y, z);
    sun.position.set(x - 2, y - 3, 5.3);
    sun.target.position.set(x, y, 0);
    renderer.render(scene, camera);
  }
  function resize() {
    const { width, height } = canvas.parentElement.getBoundingClientRect();
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    draw();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(canvas.parentElement);
  canvas.addEventListener("pointerdown", (event) => {
    drag = [event.clientX, event.clientY];
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!drag) return;
    angle -= (event.clientX - drag[0]) * 0.009;
    height = T.MathUtils.clamp(height + (event.clientY - drag[1]) * 0.008, 0.07, 1.28);
    drag = [event.clientX, event.clientY];
    draw();
  });
  canvas.addEventListener("lostpointercapture", () => {
    drag = null;
  });
  resize();
  return {
    geometry(meshes) {
      for (const old of robots.splice(0)) {
        scene.remove(old);
        old.geometry.dispose();
        old.material.dispose();
      }
      for (const m of meshes) {
        const g = new T.BufferGeometry();
        g.setAttribute("position", new T.BufferAttribute(m.vertices, 3));
        g.setIndex(new T.BufferAttribute(m.faces, 1));
        g.computeVertexNormals();
        const mesh = new T.Mesh(
          g,
          new T.MeshStandardMaterial({
            color: scaleColor(m.color),
            roughness: 0.48,
            metalness: 0.26,
          }),
        );
        mesh.matrixAutoUpdate = false;
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        robots.push(mesh);
        scene.add(mesh);
      }
    },
    frame(msg) {
      base = msg.base;
      const f = msg.frames;
      robots.forEach((mesh, i) => {
        const o = i * 12;
        orientation.set(
          f[o + 3],
          f[o + 4],
          f[o + 5],
          f[o],
          f[o + 6],
          f[o + 7],
          f[o + 8],
          f[o + 1],
          f[o + 9],
          f[o + 10],
          f[o + 11],
          f[o + 2],
          0,
          0,
          0,
          1,
        );
        mesh.matrix.copy(orientation);
        mesh.matrixWorldNeedsUpdate = true;
      });
      draw();
    },
    camera() {
      cameraIndex = (cameraIndex + 1) % presets.length;
      [angle, height, radius] = presets[cameraIndex];
      draw();
    },
  };
}
