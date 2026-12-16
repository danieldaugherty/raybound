import { createReference, decodeHit, ParticleIntersector, TraceStatus } from "../src/index.js";
import type { HitResult, ParticleScene, TraceFrame, TraceMethod, Vec3 } from "../src/index.js";

const results = document.querySelector("#results")!;
const methods: TraceMethod[] = ["quadratic", "slope"];
const frame: TraceFrame = {
  near: 0, far: 35,
  camera: {
    position: [0, 0, 0], right: [1, 0, 0], up: [0, 1, 0], forward: [0, 0, 1],
    left: -0.7, rightEdge: 0.7, bottom: -0.47, top: 0.47,
  },
};

async function run(): Promise<void> {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error("WebGPU was unavailable");
  const device = await adapter.requestDevice();
  const validationErrors: string[] = [];
  device.addEventListener("uncapturederror", event => validationErrors.push(event.error.message));
  const solver = await ParticleIntersector.create(device, { width: 35, height: 25 });
  const checks: string[] = [];

  async function validate(label: string, scene: ParticleScene, input = frame) {
    solver.prepare(scene, input);
    const encoder = device.createCommandEncoder();
    for (const method of methods) solver.encode(encoder, method);
    device.queue.submit([encoder.finish()]);

    const outputs = await Promise.all(methods.map(method => solver.readHits(method)));
    const reference = createReference(scene, input, solver.width, solver.height);
    for (let y = 0; y < solver.height; y++) {
      for (let x = 0; x < solver.width; x++) {
        const ref = reference.trace(x, y);
        for (const output of outputs) {
          const hit = decodeHit(output, y * solver.width + x);
          checkHit(label + ` (${x}, ${y})`, hit, ref, input.tolerance ?? scene.radius * 0.0005);
        }
      }
    }
    checks.push(label);
  }

  function checkHit(label: string, hit: HitResult, ref: HitResult, tolerance: number): void {
    if (hit.status !== ref.status) throw new Error(`${label}: got status ${hit.status}, expected ${ref.status}`);
    if (ref.status !== TraceStatus.Hit) return;
    if (ref.distance === 0 && hit.distance !== 0) {
      throw new Error(`${label}: a hit at the ray origin has distance ${hit.distance}`);
    }
    const epsilon = 2e-6;
    if (hit.lower > ref.upper + epsilon || hit.upper < ref.lower - epsilon ||
        hit.upper - hit.lower > tolerance || hit.distance < hit.lower || hit.distance > hit.upper) {
      throw new Error(`${label}: GPU ${JSON.stringify(hit)} vs reference ${JSON.stringify(ref)}`);
    }
  }

  try {
    await validate("Empty scene and padded readback", { radius: 1, centers: [] });
    await validate("Single particle and missed tiles", { radius: 1, centers: [[0, 0, 6]] });

    const overlapping: Vec3[] = Array.from({ length: 24 }, (_, i) =>
      [0.09 * Math.cos(i), 0.1 * Math.sin(i), 7 + (i % 5) * 0.24]);
    await validate("Dense candidate overflow and disjoint depth windows", {
      radius: 1, centers: [[0, 0, 18], [0, 0, 18], ...overlapping, [2, 1, 13]],
    });
    await validate("Camera inside the first support", { radius: 1, centers: [[0, 0, 0.1]] });
    await validate("Clip planes and overlapping particles", {
      radius: 1, centers: [[2, 0, 5], [2.4, 0, 5], [2, 0, 10]],
    }, { ...frame, near: 5, far: 8, clip: "camera-depth" });
    await validate("Reuse large buffers with a smaller particle set", { radius: 1, centers: [[1, 1, 7]] });

    const limited = await ParticleIntersector.create(device, { width: 1, height: 1, stepLimit: 1 });
    try {
      limited.prepare({ radius: 1, centers: overlapping }, frame);
      const encoder = device.createCommandEncoder();
      limited.encode(encoder);
      device.queue.submit([encoder.finish()]);
      if (decodeHit(await limited.readHits(), 0).status !== TraceStatus.Unresolved) {
        throw new Error("Limited trace was expected to be unresolved");
      }
      checks.push("Exhausted work budget returns unresolved");
    } finally {
      limited.dispose();
    }

    const tangent = await ParticleIntersector.create(device, { width: 1, height: 1 });
    try {
      const x = Math.sqrt(1 - Math.cbrt(0.25));
      tangent.prepare({ radius: 1, centers: [[x, 0, 7], [x, 0, 7]] }, frame);
      const encoder = device.createCommandEncoder();
      tangent.encode(encoder);
      device.queue.submit([encoder.finish()]);
      if (decodeHit(await tangent.readHits(), 0).status !== TraceStatus.Unresolved) {
        throw new Error("A contact indistinguishable from tangency should remain unresolved");
      }
      checks.push("Ambiguous tangency remains unresolved");
    } finally {
      tangent.dispose();
    }

    if (validationErrors.length) throw new Error(validationErrors.join("\n"));
    results.textContent = checks.map(check => `PASS ${check}`).join("\n");
    results.setAttribute("data-result", "pass");
  } finally {
    solver.dispose();
    device.destroy();
  }
}

void run().catch(error => {
  results.textContent = error instanceof Error ? error.message : String(error);
  results.setAttribute("data-result", "fail");
  console.error(error);
});
