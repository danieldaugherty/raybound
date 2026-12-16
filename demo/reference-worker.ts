import { createReference } from "../src/index.js";
import type { ParticleScene, TraceFrame } from "../src/index.js";

export interface ReferenceRequest {
  scene: ParticleScene;
  frame: TraceFrame;
  width: number;
  height: number;
}

self.addEventListener("message", ({ data }: MessageEvent<ReferenceRequest>) => {
  const { scene, frame, width, height } = data;
  try {
    const tests = createReference(scene, frame, width, height);
    const distances = new Float64Array(width * height);
    const statuses = new Uint8Array(distances.length);
    const bounds = new Float64Array(distances.length * 2);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const hit = tests.trace(x, y);
        const i = y * width + x;
        statuses[i] = hit.status;
        distances[i] = hit.distance;
        bounds[2 * i] = hit.lower;
        bounds[2 * i + 1] = hit.upper;
      }
    }
    self.postMessage({ statuses, distances, bounds }, { transfer: [statuses.buffer, distances.buffer, bounds.buffer] });
  } catch (error) {
    self.postMessage({ error: String(error) });
  }
});
