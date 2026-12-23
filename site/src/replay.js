// Each row holds 24 local joint positions and a row-major 3x3 world root rotation.
export const motionNames = { dance: "Salsa dance", wave: "Wave", walk: "Walk" };
export const parents = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21];
const stride = 81;

export function makeReplay(bytes) {
  const values = new Float32Array(bytes);
  const length = values.length / stride;
  if (!Number.isInteger(length) || length < 5 || !values.every(Number.isFinite))
    throw new Error("Invalid SMPL reference clip.");
  return {
    length,
    sample(tick) {
      // Start with 400 ms to acquire the initial pose from standing.
      const i = Math.max(0, Math.min(length - 1, tick - 20));
      const pose = values.subarray(i * stride, (i + 1) * stride);
      const root = pose.subarray(72);
      const goal = new Float32Array(390);
      [-3, -2, -1, 0, 1].forEach((offset, n) => {
        const at = Math.max(0, Math.min(length - 1, i + offset)) * stride;
        goal.set(values.subarray(at, at + 72), n * 78);
        // The ONNX encoder composes R(t)^T R(k) with the sensed robot-to-human root orientation.
        for (let j = 0; j < 3; j++)
          for (let k = 0; k < 2; k++) {
            goal[n * 78 + 72 + 2 * j + k] =
              root[j] * values[at + 72 + k] +
              root[j + 3] * values[at + 75 + k] +
              root[j + 6] * values[at + 78 + k];
          }
      });
      const points = new Float32Array(72);
      for (let j = 0; j < 24; j++)
        for (let axis = 0; axis < 3; axis++) {
          for (let k = 0; k < 3; k++)
            points[j * 3 + axis] += root[axis * 3 + k] * (pose[j * 3 + k] - pose[k]);
        }
      return { goal, target: root, points, time: i / 50 };
    },
  };
}

// A separate human reference view keeps the two bodies legible from any robot camera angle.
export function drawReference(canvas, points) {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const xy = [];
  for (let i = 0; i < 24; i++) {
    const [x, y, z] = points.subarray(i * 3, i * 3 + 3);
    xy.push([
      canvas.width * 0.5 + (0.64 * x + 0.77 * y) * canvas.height * 0.42,
      canvas.height * 0.49 - (z - 0.1 * x + 0.075 * y) * canvas.height * 0.48,
    ]);
  }
  ctx.lineCap = "round";
  const right = new Set([2, 5, 8, 11, 14, 17, 19, 21, 23]);
  for (let i = 1; i < 24; i++) {
    const a = xy[parents[i]],
      b = xy[i];
    ctx.strokeStyle = right.has(i) ? "#719d8b" : "#225446";
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(...a);
    ctx.lineTo(...b);
    ctx.stroke();
    ctx.fillStyle = ctx.strokeStyle;
    ctx.beginPath();
    ctx.arc(...b, i === 15 ? 6 : 2.8, 0, 2 * Math.PI);
    ctx.fill();
  }
}
