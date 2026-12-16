import { TILE_SIZE } from "./geometry.js";

export const intersectionWGSL: string = /* wgsl */ `
struct Frame {
  size: vec2u,
  tileColumns: u32,
  stepLimit: u32,
  grid: vec4f,
  clip: vec4f, // near, far, radius, tolerance
  flags: vec4u, // x selects camera-space clip planes
}

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> centers: array<vec4f>;
@group(0) @binding(2) var<storage, read> tiles: array<u32>;
@group(0) @binding(3) var hits: texture_storage_2d<rgba32float, write>;
override quadratic: bool = true;

const ISO = 0.5;
const SINGLE = 0.7937005259840997;
const FIELD_SLACK = 0.000003;
const SUPPORT_SLACK = 0.00001;
const CACHE_SIZE = 16u;

struct Ray {
  direction: vec3f,
  begin: u32,
  end: u32,
  count: u32,
  overflow: bool,
  projected: array<vec2f, CACHE_SIZE>,
}

fn project(direction: vec3f, index: u32) -> vec2f {
  let center = centers[tiles[index]].xyz;
  let perpendicular = cross(direction, center);
  return vec2f(dot(direction, center), 1.0 - dot(perpendicular, perpendicular));
}

fn particle(ray: ptr<function, Ray>, i: u32) -> vec2f {
  if ((*ray).overflow) {
    return project((*ray).direction, (*ray).begin + i);
  }
  return (*ray).projected[i];
}

fn nonnegativeQ(p: vec2f, t: f32) -> f32 {
  let u = t - p.x;
  return max(0.0, fma(-u, u, p.y));
}

// f and its directional derivative, in radius units.
fn sample(ray: ptr<function, Ray>, t: f32) -> vec2f {
  var density = 0.0;
  var slope = 0.0;
  for (var i = 0u; i < (*ray).count; i++) {
    let p = particle(ray, i);
    let q = nonnegativeQ(p, t);
    let square = q * q;
    density = fma(q, square, density);
    if (quadratic) {
      slope = fma(6.0 * (t - p.x), square, slope);
    }
  }
  return vec2f(ISO - density, slope);
}

fn advance(f: f32, slope: f32, L: f32, K: f32) -> f32 {
  if (f <= 0.0) { return 0.0; }
  let linear = f / L;
  if (!quadratic || K == 0.0) {
    return linear;
  }
  // Integrate max(-L, slope - K*t) to get a lower envelope for f.
  let v = max(-L, slope - FIELD_SLACK);
  let switchTime = (v + L) / K;
  let atSwitch = fma(0.5 * (v - L), switchTime, f);
  if (atSwitch > 0.0) {
    return max(linear, switchTime + atSwitch / L);
  }
  let root = sqrt(fma(2.0 * K, f, v * v));
  if (v <= 0.0) {
    return max(linear, 2.0 * f / (root - v));
  }
  return max(linear, (root + v) / K);
}

fn hit(a: f32, b: f32, near: f32, far: f32) -> vec4f {
  let radius = frame.clip.z;
  if (a == near && b == near) {
    let distance = near * radius;
    return vec4f(distance, distance, distance, 1.0);
  }
  // Cover ordinary distance and projection rounding before checking the budget.
  let padding = max(1.0, b) * 0.00000048;
  let lower = max(near, a - padding) * radius;
  let upper = min(far, b + padding) * radius;
  if (upper - lower > frame.clip.w * radius) { return unresolved(a, far); }
  return vec4f(lower + (upper-lower)*0.5, lower, upper, 1.0);
}

fn unresolved(t: f32, far: f32) -> vec4f {
  return vec4f(-1.0, t * frame.clip.z, far * frame.clip.z, 2.0);
}

fn miss() -> vec4f {
  return vec4f(-1.0, -1.0, -1.0, 0.0);
}

fn trace(pixel: vec2u) -> vec4f {
  var ray: Ray;
  let slopes = frame.grid.xy + vec2f(pixel) * frame.grid.zw;
  ray.direction = normalize(vec3f(slopes, 1.0));
  let clipFactor = select(1.0, 1.0 / ray.direction.z, frame.flags.x == 1u);
  let near = frame.clip.x * clipFactor;
  let far = frame.clip.y * clipFactor;
  let tile = (pixel.y / ${TILE_SIZE}u) * frame.tileColumns + pixel.x / ${TILE_SIZE}u;
  ray.begin = tiles[tile];
  ray.end = tiles[tile + 1u];
  var start = far;
  var last = near;
  var candidates = 0u;
  for (var i = ray.begin; i < ray.end; i++) {
    let p = project(ray.direction, i);
    if (p.y <= 0.0) { continue; }
    let span = sqrt(p.y) + SUPPORT_SLACK;
    let begin = p.x - span;
    let end = p.x + span;
    if (end < near || begin > far) { continue; }
    if (candidates < CACHE_SIZE) { ray.projected[candidates] = p; }
    candidates++;
    start = min(start, begin);
    last = max(last, end);
  }
  if (candidates == 0u) { return miss(); }
  ray.overflow = candidates > CACHE_SIZE;
  ray.count = select(candidates, ray.end - ray.begin, ray.overflow);

  start = max(start, near);
  last = min(last, far);
  var remaining = frame.stepLimit;
  while (remaining > 0u) {
    remaining--;
    let end = min(start + 2.0, last);
    var next = far;
    var peak = 0.0;
    var L = 0.0;
    var K = 0.0;
    var inWindow = 0u;
    var single = vec2f(0.0);
    for (var i = 0u; i < ray.count; i++) {
      let p = particle(&ray, i);
      if (p.y <= 0.0) { continue; }
      let span = sqrt(p.y) + SUPPORT_SLACK;
      let begin = p.x - span;
      let exit = p.x + span;
      if (exit < start) { continue; }
      if (begin > end) {
        next = min(next, begin);
        continue;
      }
      if (exit > end) { next = end; }
      let q = nonnegativeQ(p, clamp(p.x, start, end));
      peak = fma(q * q, q, peak);
      let h2 = p.y * p.y;
      L = fma(1.71731 * sqrt(p.y), h2, L);
      if (quadratic) { K = fma(4.80003, h2, K); }
      inWindow++;
      single = p;
    }

    let slack = FIELD_SLACK + f32(inWindow) * 0.0000002;
    if (peak + slack >= ISO) {
      if (inWindow == 1u) {
        // Enclose the analytic singleton root by perturbing its projected height.
        let offset = single.y - SINGLE;
        if (offset >= FIELD_SLACK) {
          let wide = sqrt(offset + FIELD_SLACK);
          let narrow = sqrt(offset - FIELD_SLACK);
          let a = max(start, single.x - wide);
          let b = max(start, single.x - narrow);
          if (b <= end && start <= single.x + narrow && b-a <= frame.clip.w * 0.95) {
            return hit(a, b, near, far);
          }
        }
      }

      var t = start;
      var checked = start;
      let boundSlack = 1.00001 + f32(inWindow) * 0.00000012;
      loop {
        if (remaining == 0u) { return unresolved(t, far); }
        remaining--;
        let s = sample(&ray, t);
        if (s.x < -slack) {
          if (t == near) { return hit(t, t, near, far); }
          if (t > checked && t-checked <= frame.clip.w * 0.95) { return hit(checked, t, near, far); }
          return unresolved(checked, far);
        }
        let step = 0.9999 * advance(max(0.0, s.x - slack), s.y, L * boundSlack, K * boundSlack);
        if (step > end - t) { break; }

        if (step < frame.clip.w * 0.5) {
          // A witnessed interior sample within tolerance closes the bracket.
          // The probe may cross a window boundary. It evaluates the full field.
          let probe = min(far, t + frame.clip.w * 0.8);
          let probeSlack = FIELD_SLACK + f32(candidates) * 0.0000002;
          if (probe > t && probe-t < frame.clip.w && sample(&ray, probe).x < -probeSlack) {
            return hit(t, probe, near, far);
          }
        }
        // Take the preceding float so rounding the updated parameter cannot extend the step.
        let rounded = t + step;
        if (rounded <= t) { return unresolved(t, far); }
        let position = bitcast<f32>(bitcast<u32>(rounded) - 1u);
        if (position <= t || position > end) { return unresolved(t, far); }
        checked = t;
        t = position;
      }
    }

    if (end >= last) { return miss(); }
    if (end <= start) { return unresolved(start, far); }
    start = min(last, max(end, next));
  }
  return unresolved(start, far);
}

@compute @workgroup_size(${TILE_SIZE}, ${TILE_SIZE})
fn intersect(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= frame.size)) { return; }
  textureStore(hits, vec2i(id.xy), trace(id.xy));
}
`;
