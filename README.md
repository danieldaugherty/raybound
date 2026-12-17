# Raybound

Raybound is an open-source graphics library in development for rendering with explicit accuracy guarantees. The goal is to reduce the amount of work a renderer does per frame while giving developers a way to check the result against a reference.

The first implementation traces rays against an implicit surface formed by overlapping particles with equal radii and compact support. It includes a TypeScript WebGPU API, WGSL intersection kernels, a Three.js adapter, and a browser comparison against a slope-only GPU baseline and an independent binary64 CPU reference.

## WebGPU performance

Raybound’s quadratic method traced intersections **13.69× to 18.37× faster** across the four tested browser and hardware combinations. Each speedup compares the quadratic and slope-only methods in the 326-particle demo and takes the median across three views.

### Windows · NVIDIA Tesla T4

[![Windows Chrome benchmark. Ray intersections were 17.28× faster and GPU frames were 6.85× faster.](docs/diagrams/windows-chrome-performance.svg)](docs/windows-gpu-results.md)

In the oblique view, GPU frame time dropped from **26.41 ms to 1.43 ms**, including Three.js canvas output. [Windows timings and accuracy results](docs/windows-gpu-results.md)

### macOS · Apple M1 Pro

#### Chrome 159 on macOS

[![macOS Chrome benchmark. Ray intersections were 17.77× faster and GPU frames were 15.78× faster.](docs/diagrams/macos-chrome-performance.svg)](docs/macos-gpu-results.md#chrome-159)

<details>
<summary><strong>View two more macOS charts</strong> · Firefox 162 and Safari 26.5</summary>

#### Firefox 162 on macOS

![macOS Firefox benchmark. Ray intersections were 13.69× faster and GPU frames were 13.00× faster.](docs/diagrams/macos-firefox-performance.svg)

#### Safari 26.5 on macOS

![macOS Safari benchmark. Ray intersections were 18.37× faster and GPU frames were 17.26× faster.](docs/diagrams/macos-safari-performance.svg)

</details>

| Browser | Intersection speedup | GPU frame speedup |
| --- | ---: | ---: |
| [Chrome 159](docs/diagrams/macos-chrome-performance.svg) | 17.77× | 15.78× |
| [Firefox 162](docs/diagrams/macos-firefox-performance.svg) | 13.69× | 13.00× |
| [Safari 26.5](docs/diagrams/macos-safari-performance.svg) | 18.37× | 17.26× |

[macOS timings, accuracy results, and raw measurements](docs/macos-gpu-results.md)

## Run the demo

```sh
npm ci
npm run dev
```

Open the localhost URL in a browser with WebGPU enabled. The demo compares the same 480 × 360 camera rays through a 326-particle scene from three preset viewpoints. Select either method to display its surface. Orange pixels indicate unresolved rays.

Each GPU method is compared with the reference. The demo reports false hits, false misses, maximum and RMS distance error in world units, disjoint hit brackets, and unresolved rays. Classification comparisons exclude unresolved rays. Distance and bracket comparisons use pairs of hits.

The baseline shares the quadratic method’s projected supports, depth windows, and stopping criteria. It advances using only the slope bound on multiparticle windows. This isolates the effect of the curvature bound. The demo uses medians of seven runs after warm-up. GPU timestamps cover the intersection compute pass and the interval from its start through Three.js canvas output. The latter includes a one-pixel copy and timestamp marker. The submit-to-completion fallback measures the intersection and full frame separately. The reported timings exclude CPU binning, buffer uploads, reference calculation, and hit readback.

## Use with WebGPU

Run `npm run build` to compile the ES module and TypeScript declarations to `dist/` and the static demo to `demo-dist/`. Use `npm run preview` to serve the production demo. Consumers can install a local tarball built with `npm pack`.

```ts
import { decodeHit, ParticleIntersector, TraceStatus } from "raybound";
import type { ParticleScene, TraceFrame } from "raybound";

const device = await (await navigator.gpu.requestAdapter())!.requestDevice();
const scene: ParticleScene = { centers: [[0, 0, 5], [0.7, 0, 5]], radius: 1 };
const frame: TraceFrame = {
  camera: {
    position: [0, 0, 0],
    right: [1, 0, 0],
    up: [0, 1, 0],
    forward: [0, 0, 1],
    left: -0.8,
    rightEdge: 0.8,
    bottom: -0.6,
    top: 0.6,
  },
  near: 0,
  far: 30,
  tolerance: 0.0005,
};

const tracer = await ParticleIntersector.create(device, { width: 320, height: 240 });
tracer.prepare(scene, frame);
const commands = device.createCommandEncoder();
tracer.encode(commands);
device.queue.submit([commands.finish()]);

// Read the texture directly in a GPU pass or read it back for validation.
const texture = tracer.output();
const hits = await tracer.readHits();
const hit = decodeHit(hits, 120 * tracer.width + 160);
if (hit.status === TraceStatus.Hit) console.log(hit.distance, hit.lower, hit.upper);
tracer.dispose();
```

The texture has format `rgba32float` and texels in top-left pixel order. Use `textureLoad` or an unfilterable float binding. Each texel contains `(distance, lower, upper, status)` in world units, with the following conventions.

| Status | Code | Result |
| --- | ---: | --- |
| Hit | 1 | Midpoint and endpoints of the hit bracket |
| Miss | 0 | All distance components are −1 |
| Unresolved | 2 | Distance −1, earliest remaining search distance, and the ray’s far clip |

A pinhole camera uses orthonormal axes and four image-plane slopes at unit forward depth. Pixel rays are normalized and pass through pixel centers. By default the clip limits measure distance along each ray. Set `clip: "camera-depth"` to use planes perpendicular to the camera’s forward axis. A ray already inside at the near clip starts with a hit at that limit. The default requested bracket width is 0.0005 times the particle radius.

Reuse an intersector for new scenes or cameras of the same resolution. Submit command buffers before preparing a different set of inputs. Each method has its own result texture, so a single submission can encode both by passing `"quadratic"` and `"slope"` to `encode`. The caller owns the device. The intersector owns and disposes its buffers and textures.

`createReference(scene, frame, width, height).trace(x, y)` offers the same result structure for a single pixel. It projects every particle independently in binary64 and searches near to far by clipping individual particle peaks and testing a curvature bound on the field’s interpolation remainder.

## Use with Three.js

Create the `WebGPURenderer` and the intersector with the same `GPUDevice`. The optional adapter targets Three.js r187 and uses `@types/three` r187 for TypeScript consumers. It supports rigid perspective cameras, including zoom and view offsets.

```ts
import { WebGPURenderer } from "three/webgpu";
import { particlesFromThree, ThreeParticlePass } from "raybound/three";

const renderer = new WebGPURenderer({ device, canvas });
await renderer.init();
renderer.setSize(tracer.width, tracer.height);

const surface = new ThreeParticlePass(tracer);
surface.prepare(particlesFromThree(points, 1), perspectiveCamera);
const commands = device.createCommandEncoder();
tracer.encode(commands);
device.queue.submit([commands.finish()]);
surface.render(renderer);
```

`particlesFromThree` reads a `Points` geometry’s positions in world space with a common world-space radius. `prepare` accepts a `ParticleScene` directly as well. It uses the camera’s near and far planes by default. The fullscreen pass samples the native hit texture without CPU readback and estimates normals from neighboring depths. Applications can use `cameraFromThree` and the raw hit texture to build their own compositing or shading pass. Dispose the Three.js pass before disposing the intersector.

## Bounds and precision

In particle-radius units, a particle restricted to a unit ray has projected center distance `t₀`, height `h = 1 − perpendicularDistance²`, and contribution `max(0, h − (t − t₀)²)³`. The isovalue is ½. A projected tile list culls spheres in screen space, then each ray projects the remaining supports. Dense rays read the entire tile list when the local cache fills. Two-radius depth windows bound the local field and allow empty intervals to be skipped and singleton intersections to be solved analytically.

For the field `f = ½ − summed contribution`, a particle contributes a slope floor of `−96 h^(5/2)/(25√5)` and a curvature floor of `−4.8 h²`. Summing these bounds over all particles overlapping a window gives `f′ ≥ −L` and `f″ ≥ −K`. For a sample with slope `v`, integrating `max(−L, v − Kt)` gives a lower bound on the field ahead inside the window. A step up to the first zero of that lower bound excludes earlier surface hits in real arithmetic. For a multiparticle hit the solver combines the excluded prefix with an interior sample within the distance budget to report a bracket.

WGSL evaluates the field in binary32 with numerical slack and outward padding. The bounds argument assumes real arithmetic, and the demo measures the floating-point results against a binary64 reference. When the solver detects insufficient progress, an ambiguous contact, or an exhausted work budget, it reports an unresolved ray. Near tangencies and scenes where the requested tolerance approaches the spacing of representable ray distances warrant checking the reference. The library operates on CPU-transformed, binary32 camera-relative inputs.

In the sibling research directory, `tracing/particles.md` describes the original particle experiments and `tracing/README.md` explains the derivative bounds. Raybound adapts the solver to tiled WebGPU traversal. The research’s published Segment Tracing timing comparison used its own C++ driver and workload.

## Verify

```sh
npm run check
npm test
npm run build
```

With the dev server running, open `/tests/webgpu.html` in a WebGPU browser to check the production compute pipelines against the CPU reference, including clipped rays, dense candidate lists, and unresolved outputs.

The WebGPU checks and all three demo views passed on an Apple silicon Mac in Chrome 159, Firefox 162, and Safari 26.5. On each browser, both GPU methods had zero false hits, false misses, and disjoint hit brackets on resolved rays. Across the three views, the quadratic method reported four unresolved rays and the slope baseline reported fourteen. This validates those browser builds on one GPU.
