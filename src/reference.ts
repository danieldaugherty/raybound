import { ISO_VALUE, prepareGeometry, TraceStatus } from "./geometry.js";
import type { HitResult, ParticleScene, TraceFrame } from "./geometry.js";

interface Support {
  t: number;
  h: number;
}

export interface ReferenceOptions {
  /** Width of the final binary64 bracket, in world units. */
  readonly tolerance?: number;
  readonly intervalLimit?: number;
}

const MISS: HitResult = Object.freeze({ status: TraceStatus.Miss, distance: -1, lower: -1, upper: -1 });
const SINGLE = Math.cbrt(ISO_VALUE);

function contribution(p: Support, t: number): number {
  const u = t - p.t;
  const q = Math.max(0, p.h - u * u);
  return q * q * q;
}

/**
 * Build an independent binary64 reference for the GPU input grid. Every trace
 * projects every particle, then searches by peak and chord bounds, nearest first.
 */
export function createReference(
  scene: ParticleScene, frame: TraceFrame, width: number, height: number,
  options: ReferenceOptions = {},
): { trace(x: number, y: number): HitResult } {
  const view = prepareGeometry(scene, frame, width, height);
  const tolerance = (options.tolerance ?? view.radius * 1e-9) / view.radius;
  const intervalLimit = options.intervalLimit ?? 4096;
  if (!Number.isFinite(tolerance) || tolerance <= 0 || !Number.isSafeInteger(intervalLimit) || intervalLimit < 1) {
    throw new RangeError("Expected a positive reference tolerance and interval limit");
  }
  const result = (a: number, b: number): HitResult => ({
    status: TraceStatus.Hit, distance: (a + (b - a) / 2) * view.radius,
    lower: a * view.radius, upper: b * view.radius,
  });
  const unresolved = (a: number, far: number): HitResult => ({
    status: TraceStatus.Unresolved, distance: -1, lower: a * view.radius, upper: far * view.radius,
  });

  return {
    trace(x, y) {
      if (!Number.isInteger(x) || !Number.isInteger(y) || x < 0 || x >= width || y < 0 || y >= height) {
        throw new RangeError("Reference pixel is outside the image");
      }
      const px = view.x0 + x * view.dx, py = view.y0 + y * view.dy;
      const invNorm = 1 / Math.hypot(px, py, 1);
      const dx = px * invNorm, dy = py * invNorm, dz = invNorm;
      const clipFactor = view.cameraDepth ? 1 / dz : 1;
      const near = view.near * clipFactor, far = view.far * clipFactor;
      const supports: Support[] = [];
      let start = far;
      let end = near;
      let curvature = 0;
      for (let i = 0; i < view.centers.length; i += 4) {
        const cx = view.centers[i], cy = view.centers[i + 1], cz = view.centers[i + 2];
        const t = cx * dx + cy * dy + cz * dz;
        const rx = cx - dx * t, ry = cy - dy * t, rz = cz - dz * t;
        const h = 1 - (rx * rx + ry * ry + rz * rz);
        if (h <= 0) continue;
        const span = Math.sqrt(h);
        if (t + span < near || t - span > far) continue;
        supports.push({ t, h });
        start = Math.min(start, Math.max(near, t - span));
        end = Math.max(end, Math.min(far, t + span));
        curvature += 6 * h * h;
      }

      if (supports.length === 0) return MISS;
      if (supports.length === 1) {
        const [p] = supports;
        if (p.h < SINGLE) return MISS;
        const span = Math.sqrt(p.h - SINGLE);
        const entry = Math.max(start, p.t - span);
        return entry <= end && entry <= p.t + span ? result(entry, entry) : MISS;
      }

      const field = (t: number) => {
        let density = 0;
        for (const p of supports) density += contribution(p, t);
        return ISO_VALUE - density;
      };
      const slack = (supports.length + 1) * 8 * Number.EPSILON;
      const stack = [{ a: start, b: end, fa: field(start), fb: field(end) }];
      let remaining = intervalLimit;
      while (stack.length) {
        const { a, b, fa, fb } = stack.pop()!;
        if (remaining-- === 0) return unresolved(a, far);
        if (fa <= 0) return result(a, a);
        const span = b - a;
        // The linear interpolation remainder is bounded by K (b-a)^2 / 8.
        if (Math.min(fa, fb) > curvature * span * span / 8 + slack) continue;
        let peak = 0;
        for (const p of supports) peak += contribution(p, Math.max(a, Math.min(b, p.t)));
        if (peak + slack < ISO_VALUE) continue;
        if (span <= tolerance) {
          if (fb <= 0) return result(a, b);
          if (Math.min(fa, fb) <= slack) {
            const probe = Math.min(end, a + 0.95 * tolerance);
            if (probe > a && field(probe) <= 0) return result(a, probe);
          }
        }
        const mid = a + span / 2;
        if (mid === a || mid === b) return unresolved(a, far);
        const fm = field(mid);
        stack.push({ a: mid, b, fa: fm, fb }, { a, b: mid, fa, fb: fm });
      }
      return MISS;
    },
  };
}
