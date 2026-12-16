export type Vec3 = readonly [number, number, number];

export interface ParticleScene {
  readonly centers: readonly Vec3[];
  readonly radius: number;
}

export interface PinholeCamera {
  readonly position: Vec3;
  readonly right: Vec3;
  readonly up: Vec3;
  readonly forward: Vec3;
  /** Image-plane slopes at the viewport edges, measured at unit forward depth. */
  readonly left: number;
  readonly rightEdge: number;
  readonly bottom: number;
  readonly top: number;
}

export interface TraceFrame {
  readonly camera: PinholeCamera;
  /** Closed interval in world units. The default measures distance along each ray. */
  readonly near: number;
  readonly far: number;
  readonly clip?: "distance" | "camera-depth";
  /** Requested maximum hit bracket width in world units. Defaults to 0.0005 particle radii. */
  readonly tolerance?: number;
}

export const TraceStatus = Object.freeze({ Miss: 0, Hit: 1, Unresolved: 2 } as const);

export interface HitResult {
  readonly status: (typeof TraceStatus)[keyof typeof TraceStatus];
  readonly distance: number;
  readonly lower: number;
  readonly upper: number;
}

export const TILE_SIZE = 8;
export const ISO_VALUE = 0.5;
const F32_EPSILON = 2 ** -23;

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

function finiteF32(value: number, label: string): number {
  const rounded = Math.fround(value);
  if (!Number.isFinite(rounded)) throw new RangeError(`${label} must be finite in binary32`);
  return rounded;
}

export function validateDimensions(width: number, height: number): void {
  if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width < 1 || height < 1) {
    throw new RangeError("Image dimensions must be positive integers");
  }
}

export function prepareGeometry(scene: ParticleScene, frame: TraceFrame, width: number, height: number) {
  validateDimensions(width, height);
  const { camera } = frame;
  const axes = [camera.right, camera.up, camera.forward];
  if (!camera.position.every(Number.isFinite) || axes.some(axis => !axis.every(Number.isFinite)) ||
      axes.some((axis, i) => Math.abs(dot(axis, axis) - 1) > 1e-6 ||
        axes.slice(0, i).some(other => Math.abs(dot(axis, other)) > 1e-6))) {
    throw new RangeError("The camera needs a finite position and orthonormal axes");
  }

  const radius = finiteF32(scene.radius, "Radius");
  if (radius <= 0) throw new RangeError("Radius must be positive");
  const near = finiteF32(frame.near / radius, "Near distance");
  const far = finiteF32(frame.far / radius, "Far distance");
  const tolerance = finiteF32((frame.tolerance ?? radius * 0.0005) / radius, "Tolerance");
  finiteF32(frame.far, "World-space far distance");
  if (frame.near < 0 || near >= far || tolerance <= 0) {
    throw new RangeError("Expected 0 ≤ near < far and positive tolerance");
  }

  const dx = finiteF32((camera.rightEdge - camera.left) / width, "Horizontal pixel step");
  const dy = finiteF32((camera.bottom - camera.top) / height, "Vertical pixel step");
  const x0 = finiteF32(camera.left + dx / 2, "First pixel x");
  const y0 = finiteF32(camera.top + dy / 2, "First pixel y");
  finiteF32(camera.rightEdge, "Right viewport edge");
  finiteF32(camera.bottom, "Bottom viewport edge");
  if (dx <= 0 || dy >= 0) throw new RangeError("Viewport edges must be ordered");

  const centers = new Float32Array(scene.centers.length * 4);
  for (const [index, center] of scene.centers.entries()) {
    const relative: Vec3 = [
      (center[0] - camera.position[0]) / radius,
      (center[1] - camera.position[1]) / radius,
      (center[2] - camera.position[2]) / radius,
    ];
    for (const [axis, basis] of axes.entries()) {
      const coordinate = finiteF32(dot(relative, basis), "Camera-relative particle center");
      if (Math.abs(coordinate) > 2 ** 60) {
        throw new RangeError("Camera-relative particle centers must permit squared distances in binary32");
      }
      centers[index * 4 + axis] = coordinate;
    }
  }

  const cameraDepth = frame.clip === "camera-depth";
  const maxX = Math.max(Math.abs(x0), Math.abs(x0 + (width - 1) * dx));
  const maxY = Math.max(Math.abs(y0), Math.abs(y0 + (height - 1) * dy));
  const maxLength = Math.hypot(maxX, maxY, 1);
  if (maxLength > 2 ** 60) throw new RangeError("Viewport slopes must permit squared lengths in binary32");
  if (cameraDepth) {
    finiteF32(far * maxLength, "Maximum normalized ray distance");
    finiteF32(far * radius * maxLength, "Maximum world-space ray distance");
  }

  return { width, height, radius, near, far, tolerance, dx, dy, x0, y0, centers, cameraDepth };
}

export type Geometry = ReturnType<typeof prepareGeometry>;

function tileSpan(
  coordinate: number, depth: number, radius: number,
  pixelOrigin: number, pixelStep: number, tileCount: number,
): [number, number] {
  const k = (depth - radius) * (depth + radius);
  const projectedCenter = coordinate * depth / k;
  const halfSpan = radius * Math.sqrt(k + coordinate * coordinate) / k;
  const pixelCenter = (projectedCenter - pixelOrigin) / pixelStep;
  const pixelRadius = halfSpan / Math.abs(pixelStep);
  // Round outwards and include one pixel for evaluation of the grid on the GPU.
  return [
    Math.max(0, Math.floor((pixelCenter - pixelRadius - 1) / TILE_SIZE)),
    Math.min(tileCount - 1, Math.floor((pixelCenter + pixelRadius + 1) / TILE_SIZE)),
  ];
}

export function binParticles(view: Geometry, maxBytes: number): Uint32Array<ArrayBuffer> {
  const columns = Math.ceil(view.width / TILE_SIZE);
  const rows = Math.ceil(view.height / TILE_SIZE);
  const tileCount = columns * rows;
  if ((tileCount + 1) * 4 > maxBytes) throw new RangeError("Tile offsets exceed the storage buffer limit");

  // Each tile's list is stored in one contiguous slice after the offset table.
  const counts = new Uint32Array(tileCount);
  const spans: [number, number, number, number, number][] = [];
  let references = tileCount + 1;
  for (let p = 0; p < view.centers.length; p += 4) {
    const x = view.centers[p], y = view.centers[p + 1], z = view.centers[p + 2];
    // Pad the projected sphere before evaluating the analytic slope extrema.
    const support = 1 + 16 * F32_EPSILON * Math.hypot(x, y, z);
    if (z < -support) continue;
    const [x0, x1] = z > support
      ? tileSpan(x, z, support, view.x0, view.dx, columns)
      : [0, columns - 1];
    const [y0, y1] = z > support
      ? tileSpan(y, z, support, view.y0, view.dy, rows)
      : [0, rows - 1];
    if (x0 > x1 || y0 > y1) continue;
    references += (x1 - x0 + 1) * (y1 - y0 + 1);
    if (references * 4 > maxBytes || references > 0xffffffff) {
      throw new RangeError("Particle tile lists exceed the storage buffer limit");
    }
    spans.push([p / 4, x0, x1, y0, y1]);
    for (let row = y0; row <= y1; row++) {
      for (let column = x0; column <= x1; column++) counts[row * columns + column]++;
    }
  }

  const bins = new Uint32Array(references);
  let offset = tileCount + 1;
  for (let tile = 0; tile < tileCount; tile++) {
    bins[tile] = offset;
    offset += counts[tile];
    counts[tile] = bins[tile];
  }
  bins[tileCount] = offset;
  for (const [particle, x0, x1, y0, y1] of spans) {
    for (let row = y0; row <= y1; row++) {
      for (let column = x0; column <= x1; column++) {
        const tile = row * columns + column;
        bins[counts[tile]++] = particle;
      }
    }
  }
  return bins;
}
