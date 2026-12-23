import * as T from "three";
import { RoundedBoxGeometry } from "./RoundedBoxGeometry.js";

export function render(meshes, poses, trackedPoints) {
  const canvas = document.querySelector("canvas");
  const renderer = new T.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setSize(2200, 900, false);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFSoftShadowMap;
  const scene = new T.Scene();
  scene.background = new T.Color(0xf8f8f1);
  const camera = new T.OrthographicCamera(-4.55, 4.55, 1.86, -1.86, 0.1, 80);
  camera.up.set(0, 0, 1);
  camera.position.set(3.25, -13.5, 6.15);
  camera.lookAt(0, 0.05, 0.78);
  const sky = new T.HemisphereLight(0xfff9e8, 0xbac9c1, 2);
  sky.position.z = 8;
  scene.add(sky);
  const sun = new T.DirectionalLight(0xfff2d9, 2.8);
  sun.position.set(-3.4, -4.7, 9);
  sun.castShadow = true;
  Object.assign(sun.shadow.camera, { left: -6, right: 6, top: 4, bottom: -4, near: 0.2, far: 24 });
  sun.shadow.mapSize.set(4096, 4096);
  sun.shadow.bias = -0.00025;
  sun.shadow.normalBias = 0.007;
  scene.add(sun, sun.target);
  const mats = new Map(),
    up = new T.Vector3(0, 1, 0);
  function material(c) {
    if (!mats.has(c)) mats.set(c, new T.MeshStandardMaterial({ color: c, roughness: 0.72 }));
    return mats.get(c);
  }
  function mesh(parent, geo, c, x, y, z) {
    const m = new T.Mesh(geo, material(c));
    m.castShadow = m.receiveShadow = true;
    m.position.set(x, y, z);
    parent.add(m);
    return m;
  }
  function box(p, x, y, z, w, d, h, c, r = 0.012) {
    return mesh(p, new RoundedBoxGeometry(w, d, h, 3, Math.min(r, w * 0.44, d * 0.44, h * 0.44)), c, x, y, z);
  }
  function ball(p, x, y, z, w, d, h, c) {
    const m = mesh(p, new T.SphereGeometry(1, 27, 20), c, x, y, z);
    m.scale.set(w, d, h);
    return m;
  }
  function rod(p, a, b, r1, r2, c) {
    const va = new T.Vector3(...a),
      vb = new T.Vector3(...b),
      v = vb.clone().sub(va);
    const m = mesh(
      p,
      new T.CylinderGeometry(r2, r1, v.length(), 20),
      c,
      ...va.clone().add(vb).multiplyScalar(0.5).toArray(),
    );
    m.quaternion.setFromUnitVectors(up, v.normalize());
    return m;
  }
  function tube(p, coords, r, c) {
    const pts = coords.map((a) => new T.Vector3(...a));
    return mesh(p, new T.TubeGeometry(new T.CatmullRomCurve3(pts), 32, r, 9, false), c, 0, 0, 0);
  }
  function group(p, x = 0, y = 0, z = 0) {
    const g = new T.Group();
    g.position.set(x, y, z);
    p.add(g);
    return g;
  }
  const wood = 0xc89c71,
    ink = 0x263f43,
    steel = 0x9faeaa,
    blue = 0x49696f,
    oat = 0xece1c6,
    ivory = 0xf4eee1,
    green = 0x718c80,
    skin = 0xbc7557,
    hair = 0x382d30,
    sweater = 0xbd603c,
    pants = 0x3b535f;
  const ground = new T.Mesh(new T.PlaneGeometry(120, 120), new T.ShadowMaterial({ opacity: 0.15 }));
  ground.receiveShadow = true;
  ground.position.z = -0.116;
  scene.add(ground);
  // Two raised cutaway floors separate the operator's desk from the robot's environment.
  box(scene, -2.75, 0, -0.059, 2.67, 1.94, 0.114, blue, 0.07);
  box(scene, -2.75, 0, -0.009, 2.66, 1.93, 0.037, 0xe5d9c0, 0.04);
  box(scene, 1.46, 0.06, -0.06, 4.85, 2.24, 0.115, blue, 0.08);
  box(scene, 1.46, 0.06, -0.008, 4.84, 2.23, 0.035, 0xd6e0d5, 0.045);
  for (let i = 0; i < 8; i++) box(scene, -0.7 + i * 0.61, 0.06, 0.011, 0.009, 2.13, 0.003, 0xb7c9ba, 0.001);
  for (const y of [-0.62, 0.0, 0.62]) box(scene, 1.46, y, 0.011, 4.72, 0.009, 0.003, 0xb7c9ba, 0.001);
  // Sculpted seated figure facing the desk. The nearer arm is bent around its controller.
  const op = group(scene, -3.3, -0.12, 0.02);
  const chair = 0x526b70;
  for (let i = 0; i < 5; i++) {
    const a = (i * 2 * Math.PI) / 5;
    const x = 0.28 * Math.cos(a),
      y = 0.28 * Math.sin(a);
    rod(op, [0, 0, 0.13], [x, y, 0.075], 0.029, 0.026, ink);
    ball(op, x, y, 0.052, 0.055, 0.037, 0.047, ink);
  }
  rod(op, [0, 0, 0.13], [0, 0, 0.44], 0.05, 0.039, steel);
  box(op, -0.035, 0, 0.46, 0.46, 0.49, 0.105, chair, 0.055);
  box(op, -0.235, 0, 0.71, 0.09, 0.47, 0.45, chair, 0.044).rotation.y = -0.13;
  for (const sign of [-1, 1]) {
    rod(op, [-0.07, 0.23 * sign, 0.47], [-0.07, 0.235 * sign, 0.65], 0.02, 0.022, ink);
    box(op, -0.03, 0.245 * sign, 0.66, 0.27, 0.065, 0.045, ink);
    const hip = [0.005, 0.105 * sign, 0.525],
      knee = [0.335, 0.132 * sign, 0.51],
      ankle = [0.36 + 0.035 * sign, 0.16 * sign, 0.136];
    rod(op, hip, knee, 0.117, 0.089, pants);
    ball(op, ...knee, 0.094, 0.091, 0.094, pants);
    rod(op, knee, ankle, 0.086, 0.056, pants);
    box(op, ankle[0] + 0.047, ankle[1], 0.08, 0.243, 0.121, 0.108, ivory, 0.046);
    box(op, ankle[0] + 0.055, ankle[1], 0.038, 0.248, 0.125, 0.031, 0xcbb79e, 0.014);
  }
  ball(op, 0, 0, 0.58, 0.145, 0.209, 0.13, pants);
  const outline = [
    [0.145, 0.57],
    [0.155, 0.62],
    [0.165, 0.79],
    [0.174, 0.89],
    [0.16, 0.962],
    [0.09, 1.002],
  ];
  const torso = mesh(
    op,
    new T.LatheGeometry(
      outline.map(([r, z]) => new T.Vector2(r, z)),
      34,
    ),
    sweater,
    -0.052,
    0,
    0,
  );
  torso.rotation.x = Math.PI / 2;
  torso.scale.set(1, 1, 1.26);
  rod(op, [-0.042, 0, 0.95], [-0.025, 0, 1.1], 0.079, 0.073, skin);
  ball(op, -0.03, 0, 1.159, 0.119, 0.11, 0.157, skin);
  ball(op, 0.064, 0, 1.143, 0.049, 0.057, 0.076, skin);
  ball(op, 0.09, 0, 1.164, 0.045, 0.034, 0.035, skin);
  ball(op, -0.06, 0, 1.247, 0.133, 0.116, 0.098, hair);
  for (let i = 0; i < 10; i++) {
    const t = (i * Math.PI) / 5;
    ball(
      op,
      -0.061 + 0.096 * Math.cos(t),
      0.084 * Math.sin(t),
      1.257 + 0.012 * Math.sin(3 * t),
      0.048,
      0.042,
      0.052,
      hair,
    );
  }
  for (const sign of [-1, 1]) ball(op, -0.048, sign * 0.105, 1.165, 0.034, 0.023, 0.046, skin);
  // Wraparound Pico-style visor, black faceplate, head strap and controller tracking rings.
  box(op, -0.028, 0, 1.206, 0.222, 0.231, 0.058, ivory, 0.024);
  tube(
    op,
    [
      [-0.144, 0, 1.205],
      [-0.125, 0, 1.293],
      [-0.044, 0, 1.33],
      [0.045, 0, 1.302],
      [0.088, 0, 1.235],
    ],
    0.015,
    ivory,
  );
  box(op, 0.083, 0, 1.205, 0.118, 0.276, 0.133, ivory, 0.042);
  box(op, 0.132, 0, 1.203, 0.046, 0.243, 0.1, ink, 0.02);
  for (const sign of [-1, 1]) {
    ball(op, 0.15, sign * 0.092, 1.219, 0.008, 0.012, 0.012, blue);
    const shoulder = [-0.034, 0.188 * sign, 0.924],
      elbow = [0.046, 0.229 * sign, 0.717 + 0.037 * sign],
      wrist = [0.29 + 0.055 * sign, 0.23 * sign, 0.84 + 0.06 * sign];
    ball(op, ...shoulder, 0.094, 0.088, 0.087, sweater);
    rod(op, shoulder, elbow, 0.087, 0.066, sweater);
    ball(op, ...elbow, 0.066, 0.065, 0.068, sweater);
    rod(op, elbow, wrist, 0.064, 0.04, sweater);
    const [x, y, z] = wrist;
    ball(op, x + 0.037, y, z + 0.009, 0.056, 0.04, 0.042, skin);
    rod(op, [x + 0.055, y, z - 0.01], [x + 0.085, y, z + 0.105], 0.025, 0.032, ivory);
    ball(op, x + 0.081, y, z + 0.1, 0.046, 0.037, 0.021, ink);
    const ring = mesh(op, new T.TorusGeometry(0.054, 0.009, 10, 40), ivory, x + 0.096, y, z + 0.093);
    ring.rotation.y = 0.72;
    ring.rotation.x = 0.78 * sign;
    ball(op, x + 0.05, y - 0.024 * sign, z + 0.025, 0.025, 0.025, 0.037, skin);
  }
  // Desk and monitor. The screen faces the operator, leaving both controllers visible.
  const desk = group(scene, -2.39, 0.29, 0.018);
  box(desk, 0, 0, 0.732, 0.72, 1.07, 0.064, wood, 0.026);
  for (const x of [-0.28, 0.28])
    for (const y of [-0.45, 0.45]) box(desk, x, y, 0.361, 0.055, 0.055, 0.72, ink);
  box(desk, 0.13, 0.13, 0.777, 0.18, 0.26, 0.027, ink);
  box(desk, 0.17, 0.13, 0.88, 0.042, 0.06, 0.2, steel);
  box(desk, 0.166, 0.13, 1.076, 0.05, 0.664, 0.398, ink, 0.02);
  box(desk, 0.136, 0.13, 1.077, 0.01, 0.625, 0.359, blue, 0.003);
  box(desk, -0.035, 0.07, 0.777, 0.18, 0.37, 0.018, steel);
  for (let i = 0; i < 4; i++)
    for (let j = 0; j < 10; j++)
      box(desk, -0.094 + i * 0.039, -0.088 + j * 0.033, 0.79, 0.023, 0.023, 0.008, ivory, 0.002);
  rod(desk, [0.1, -0.329, 0.765], [0.1, -0.329, 0.875], 0.047, 0.052, oat);
  const mugHandle = mesh(desk, new T.TorusGeometry(0.032, 0.009, 9, 24), oat, 0.1, -0.378, 0.825);
  mugHandle.rotation.y = Math.PI / 2;
  // Cutaway kitchen with tile backsplash, apron sink, induction hob and range hood.
  const kit = group(scene, 0, 0, 0.016);
  box(kit, 1.63, 1.05, 0.74, 4.29, 0.105, 1.48, 0xe4e6d8, 0.018);
  for (let i = 0; i < 20; i++) box(kit, -0.43 + 0.218 * i, 0.993, 1.105, 0.008, 0.008, 0.69, 0xc6cfc1, 0.001);
  for (const z of [0.84, 1.04, 1.25, 1.45]) box(kit, 1.64, 0.992, z, 4.19, 0.008, 0.008, 0xc6cfc1, 0.001);
  box(kit, 1.64, 0.77, 0.398, 4.16, 0.52, 0.76, green, 0.02);
  box(kit, 1.64, 0.755, 0.802, 4.25, 0.63, 0.068, ivory, 0.023);
  for (let i = 0; i < 6; i++) {
    const x = -0.091 + i * 0.691;
    box(kit, x, 0.489, 0.403, 0.66, 0.035, 0.675, i === 3 ? 0x849a8d : green, 0.016);
    if (i !== 3) box(kit, x + 0.153, 0.454, 0.649, 0.168, 0.032, 0.026, 0xd9c9a6, 0.01);
  }
  box(kit, 1.978, 0.458, 0.449, 0.535, 0.03, 0.385, ink, 0.022);
  box(kit, 1.978, 0.428, 0.623, 0.54, 0.04, 0.032, steel, 0.01);
  box(kit, 1.978, 0.739, 0.842, 0.665, 0.406, 0.016, ink, 0.012);
  for (const x of [1.82, 2.13])
    for (const y of [0.63, 0.83]) {
      const ring = mesh(kit, new T.TorusGeometry(0.073, 0.004, 6, 24), steel, x, y, 0.854);
    }
  box(kit, 0.49, 0.738, 0.841, 0.56, 0.35, 0.014, steel, 0.006);
  box(kit, 0.49, 0.738, 0.85, 0.466, 0.27, 0.012, 0x718785, 0.006);
  tube(
    kit,
    [
      [0.53, 0.937, 0.832],
      [0.53, 0.937, 1.035],
      [0.53, 0.901, 1.098],
      [0.53, 0.823, 1.088],
      [0.53, 0.802, 1.022],
    ],
    0.015,
    steel,
  );
  box(kit, 1.98, 0.919, 1.424, 0.56, 0.23, 0.07, steel, 0.025);
  box(kit, 1.98, 1.0, 1.55, 0.24, 0.11, 0.25, steel);
  for (const x of [2.77, 3.41]) {
    box(kit, x, 0.92, 1.35, 0.6, 0.28, 0.42, wood, 0.02);
    box(kit, x, 0.765, 1.35, 0.577, 0.023, 0.39, 0xc9ab81, 0.01);
    box(kit, x + 0.19, 0.739, 1.25, 0.064, 0.018, 0.015, ink, 0.005);
  }
  box(kit, 3.18, 0.69, 0.855, 0.42, 0.24, 0.032, wood);
  rod(kit, [3.23, 0.76, 0.871], [3.23, 0.76, 1.012], 0.063, 0.077, 0xc18662);
  for (let i = 0; i < 7; i++) {
    const a = i * 2.4;
    const x = 3.23 + 0.083 * Math.cos(a),
      y = 0.76 + 0.064 * Math.sin(a),
      z = 1.1 + 0.057 * Math.sin(i * 1.3);
    rod(kit, [3.23, 0.76, 1.005], [x, y, z], 0.005, 0.003, green);
    const leaf = ball(kit, x, y, z, 0.049, 0.018, 0.034, 0x58785c);
    leaf.rotation.z = a;
  }
  // All three silhouettes use the same G1 geometry with measured poses from the browser policy.
  const geometries = meshes.map((m) => {
    const g = new T.BufferGeometry();
    g.setAttribute("position", new T.BufferAttribute(m.vertices, 3));
    g.setIndex(new T.BufferAttribute(m.faces, 1));
    g.computeVertexNormals();
    return g;
  });
  const locations = [
    [-0.59, -0.48, 0.12],
    [0.91, -0.45, 0.22],
    [2.62, 0.03, 1.09],
  ];
  const robots = [];
  poses.forEach((pose, index) => {
    const [x, y, angle] = locations[index],
      robot = group(scene, x, y, 0.012);
    robots.push(robot);
    robot.rotation.z = angle;
    const f = pose.frames;
    meshes.forEach((m, i) => {
      const o = i * 12,
        light = m.color > 0.55,
        shell = [0xc4d0cc, 0xdbe2dc, 0xe4e6df],
        joint = [0x536768, 0x3d5356, 0x2a4146];
      const piece = mesh(robot, geometries[i], light ? shell[index] : joint[index], 0, 0, 0);
      piece.matrixAutoUpdate = false;
      piece.matrix.set(
        f[o + 3],
        f[o + 4],
        f[o + 5],
        f[o] - pose.base[0],
        f[o + 6],
        f[o + 7],
        f[o + 8],
        f[o + 1] - pose.base[1],
        f[o + 9],
        f[o + 10],
        f[o + 11],
        f[o + 2],
        0,
        0,
        0,
        1,
      );
    });
  });
  // A dotted footprint path ties the captured poses together.
  const path = new T.CatmullRomCurve3([
    new T.Vector3(-0.68, -0.66, 0.022),
    new T.Vector3(0.65, -0.68, 0.022),
    new T.Vector3(1.72, -0.55, 0.022),
    new T.Vector3(2.62, -0.18, 0.022),
  ]);
  for (let i = 0; i < 24; i++) {
    const a = path.getPointAt(i / 24),
      b = path.getPointAt((i + 0.48) / 24);
    rod(scene, a.toArray(), b.toArray(), 0.009, 0.009, 0x73918b);
  }
  if (trackedPoints) {
    // Pose the standing performer directly from the same CMU reference displayed in the lab.
    const person = group(scene);
    const p = Array.from({ length: 24 }, (_, i) => Array.from(trackedPoints.slice(i * 3, i * 3 + 3)));
    const floorZ = Math.min(p[7][2], p[8][2], p[10][2], p[11][2]) - 0.035;
    p.forEach((v) => {
      v[2] -= floorZ;
    });
    const suit = 0x306d77,
      trim = 0x243e53,
      face = 0xa8674d,
      marker = 0xf4d899;
    const part = (a, b, r1, r2, color) => rod(person, p[a], p[b], r1, r2, color);
    const at = (i, dx, dy, dz) => [p[i][0] + dx, p[i][1] + dy, p[i][2] + dz];
    ball(person, ...p[0], 0.135, 0.174, 0.145, trim);
    part(0, 9, 0.14, 0.147, suit);
    ball(person, ...at(9, 0, 0, -0.012), 0.13, 0.178, 0.144, suit);
    for (const [hip, knee, ankle, foot, sh, el, wr, hand, side] of [
      [1, 4, 7, 10, 16, 18, 20, 22, 1],
      [2, 5, 8, 11, 17, 19, 21, 23, -1],
    ]) {
      part(hip, knee, 0.096, 0.069, trim);
      ball(person, ...p[knee], 0.074, 0.071, 0.071, trim);
      part(knee, ankle, 0.07, 0.045, trim);
      part(ankle, foot, 0.056, 0.05, ivory);
      box(person, ...at(foot, -0.023, 0, -0.008), 0.182, 0.11, 0.073, ivory, 0.032);
      ball(person, ...p[sh], 0.081, 0.079, 0.08, suit);
      part(sh, el, 0.069, 0.049, suit);
      ball(person, ...p[el], 0.049, 0.051, 0.048, suit);
      part(el, wr, 0.047, 0.031, suit);
      part(wr, hand, 0.035, 0.027, face);
      ball(person, ...p[hand], 0.036, 0.026, 0.046, face);
      for (const j of [sh, el, wr, knee, ankle])
        ball(person, ...at(j, 0.033, side * 0.032, 0), 0.014, 0.014, 0.014, marker);
    }
    part(12, 15, 0.056, 0.058, face);
    const head = at(15, 0, 0, 0.008);
    ball(person, ...head, 0.106, 0.099, 0.138, face);
    ball(person, ...at(15, 0.102, 0, 0.0), 0.035, 0.028, 0.031, face);
    ball(person, ...at(15, -0.015, 0, 0.085), 0.105, 0.101, 0.076, hair);
    ball(person, ...at(15, -0.098, 0, 0.112), 0.059, 0.055, 0.061, hair);
    for (const sign of [-1, 1]) {
      ball(person, ...at(15, 0.087, 0.049 * sign, 0.029), 0.008, 0.008, 0.008, ink);
      ball(person, ...at(15, -0.013, 0.093 * sign, -0.006), 0.025, 0.017, 0.034, face);
    }
    ball(person, ...at(9, 0.128, 0, 0.034), 0.014, 0.014, 0.014, marker);
    const lit = new Set([sky, sun, sun.target, ground]);
    function portrait(items, direction, width, height) {
      for (const child of scene.children) child.visible = lit.has(child) || items.includes(child);
      scene.background = null;
      renderer.setClearColor(0xffffff, 0);
      renderer.setSize(width, height, false);
      scene.updateMatrixWorld(true);
      const bounds = new T.Box3();
      for (const item of items) bounds.expandByObject(item, true);
      const target = bounds.getCenter(new T.Vector3());
      camera.position.copy(target).add(new T.Vector3(...direction).normalize().multiplyScalar(8));
      camera.lookAt(target);
      camera.updateMatrixWorld(true);
      const spread = new T.Box3();
      for (const x of [bounds.min.x, bounds.max.x])
        for (const y of [bounds.min.y, bounds.max.y])
          for (const z of [bounds.min.z, bounds.max.z]) {
            spread.expandByPoint(new T.Vector3(x, y, z).applyMatrix4(camera.matrixWorldInverse));
          }
      const ext = spread.getSize(new T.Vector3()),
        ratio = width / height;
      const half = Math.max(ext.y / 2, ext.x / (2 * ratio)) * 1.01;
      Object.assign(camera, { left: -half * ratio, right: half * ratio, top: half, bottom: -half });
      camera.updateProjectionMatrix();
      ground.position.z = bounds.min.z - 0.004;
      renderer.render(scene, camera);
      return canvas.toDataURL("image/png");
    }
    return {
      operator: portrait([op, desk], [0.38, -1, 0.36], 760, 580),
      performer: portrait([person], [1, -0.67, 0.14], 520, 670),
      robot: portrait([robots[0]], [0.82, -1, 0.28], 470, 610),
    };
  }
  renderer.render(scene, camera);
  return canvas.toDataURL("image/png");
}
