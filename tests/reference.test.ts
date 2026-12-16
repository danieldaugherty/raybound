import assert from "node:assert/strict";
import test from "node:test";
import { BufferGeometry, Float32BufferAttribute, Group, PerspectiveCamera, Points, Vector3 } from "three";
import { binParticles, prepareGeometry } from "../src/geometry.js";
import type { ParticleScene, TraceFrame, Vec3 } from "../src/index.js";
import { createReference, TraceStatus } from "../src/index.js";
import { cameraFromThree, particlesFromThree } from "../src/three.js";

const frame: TraceFrame = {
  camera: {
    position: [0, 0, 0], right: [1, 0, 0], up: [0, 1, 0], forward: [0, 0, 1],
    left: -0.5, rightEdge: 0.5, bottom: -0.5, top: 0.5,
  },
  near: 0,
  far: 30,
};

const trace = (scene: ParticleScene, options: Partial<TraceFrame> = {}) =>
  createReference(scene, { ...frame, ...options }, 1, 1).trace(0, 0);

test("binary64 reference agrees with the analytic singleton and clips both ends", () => {
  const scene: ParticleScene = { radius: 2, centers: [[0, 0, 6], [4, 0, 6]] };
  const expected = 6 - 2 * Math.sqrt(1 - Math.cbrt(0.5));
  const result = trace(scene);
  assert.equal(result.status, TraceStatus.Hit);
  assert.ok(Math.abs(result.distance - expected) < 1e-12);
  assert.equal(trace(scene, { far: 5 }).status, TraceStatus.Miss);
  assert.equal(trace(scene, { near: 6 }).distance, 6);
  assert.equal(trace(scene, { near: 7 }).status, TraceStatus.Miss);
  assert.equal(trace({ radius: 1, centers: [] }).status, TraceStatus.Miss);
});

test("reference searches multiple disjoint overlapping components from near to far", () => {
  const scene: ParticleScene = {
    radius: 1, centers: [[0, 0, 18], [0, 0, 7], [0, 0, 18], [0, 0, 7]],
  };
  const expected = 7 - Math.sqrt(1 - Math.cbrt(0.25));
  const result = trace(scene);
  assert.equal(result.status, TraceStatus.Hit);
  assert.ok(result.lower <= expected && result.upper >= expected);
  assert.ok(result.upper - result.lower <= 1e-9);
  assert.equal(trace(scene, { near: 7 }).distance, 7);
  assert.ok(Math.abs(trace(scene, { near: 9 }).distance - expected - 11) < 1e-9);
  assert.equal(
    createReference(scene, frame, 1, 1, { intervalLimit: 1 }).trace(0, 0).status,
    TraceStatus.Unresolved,
  );
});

test("camera-depth clipping follows an off-axis ray through the near plane", () => {
  const camera = { ...frame.camera, left: 0.25, rightEdge: 0.75 };
  const scene: ParticleScene = { radius: 1, centers: [[2, 0, 4]] };
  assert.equal(trace(scene, { camera, far: 3.9 }).status, TraceStatus.Miss);
  assert.equal(trace(scene, { camera, far: 3.9, clip: "camera-depth" }).status, TraceStatus.Hit);
});

test("tile lists include every support reached by the independent reference", () => {
  const centers: Vec3[] = [[0.2, -0.2, 0.8], [0, 0, -1.5], [8, -13, 19]];
  let state = 127;
  const next = () => ((state = (Math.imul(1664525, state) + 1013904223) >>> 0) / 2 ** 32);
  for (let i = 0; i < 32; i++) centers.push([next() * 8 - 4, next() * 7 - 3.5, next() * 22 + 1]);
  const width = 37, height = 29, radius = 1;
  const view = prepareGeometry({ centers, radius }, frame, width, height);
  const bins = binParticles(view, 65536);
  for (const [index, center] of centers.entries()) {
    const reference = createReference({ radius, centers: [center] }, frame, width, height);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        if (reference.trace(x, y).status !== TraceStatus.Hit) continue;
        const tile = Math.floor(y / 8) * Math.ceil(width / 8) + Math.floor(x / 8);
        assert.ok(bins.subarray(bins[tile], bins[tile + 1]).includes(index), `particle ${index} at ${x},${y}`);
      }
    }
  }
});

test("the Three.js adapter preserves a parented camera and an off-center viewport", () => {
  const parent = new Group();
  parent.position.set(1, 2, 3);
  parent.rotation.y = 0.6;
  const camera = new PerspectiveCamera(55, 4 / 3, 0.1, 200);
  camera.zoom = 1.4;
  camera.setViewOffset(640, 480, 160, 0, 320, 240);
  parent.add(camera);
  const pinhole = cameraFromThree(camera);
  const sx = pinhole.left * 0.25 + pinhole.rightEdge * 0.75;
  const sy = pinhole.bottom * 0.75 + pinhole.top * 0.25;
  const expected = new Vector3(0.5, -0.5, 0).unproject(camera).sub(new Vector3(...pinhole.position)).normalize();
  const actual = new Vector3(...pinhole.forward)
    .addScaledVector(new Vector3(...pinhole.right), sx)
    .addScaledVector(new Vector3(...pinhole.up), sy)
    .normalize();
  assert.ok(actual.distanceTo(expected) < 1e-12);

  const geometry = new BufferGeometry().setAttribute("position", new Float32BufferAttribute([1, 2, 3], 3));
  const points = new Points(geometry);
  points.scale.setScalar(2);
  points.position.set(-1, 3, 5);
  assert.deepEqual(particlesFromThree(points, 2), { centers: [[1, 7, 11]], radius: 2 });
});

test("invalid camera, radius and image dimensions fail before indexing", () => {
  const scene: ParticleScene = { radius: 1, centers: [] };
  assert.throws(() => trace({ ...scene, radius: 0 }), RangeError);
  assert.throws(() => trace(scene, { camera: { ...frame.camera, up: [1, 0, 0] } }), RangeError);
  assert.throws(() => createReference(scene, frame, 0, 10), RangeError);
});
