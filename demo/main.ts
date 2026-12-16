import { WebGPURenderer } from "three/webgpu";
import { ParticleIntersector, TraceStatus } from "../src/index.js";
import type { TraceFrame, TraceMethod } from "../src/index.js";
import { ThreeParticlePass } from "../src/three.js";
import type { ReferenceRequest } from "./reference-worker.js";
import { cameraForView, HEIGHT, interlacedRings, WIDTH } from "./scenes.js";
import { FrameTimer } from "./timing.js";
import type { Timing } from "./timing.js";
import "./style.css";

interface ReferenceGrid {
  statuses: Uint8Array;
  distances: Float64Array;
  bounds: Float64Array;
}

const el = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = el<HTMLCanvasElement>("scene");
const status = el("status");
const viewportMessage = el("viewport-message");
const run = el<HTMLButtonElement>("run");
const camera = el<HTMLSelectElement>("camera");
const display = el<HTMLSelectElement>("method");
const selected = () => display.value as TraceMethod;
const scene = interlacedRings();
const formatInt = new Intl.NumberFormat();
const sceneInfo = `${formatInt.format(scene.centers.length)} particles · ${WIDTH} × ${HEIGHT} rays`;
el("scene-info").textContent = sceneInfo;

function reference(frame: TraceFrame): Promise<ReferenceGrid> {
  const worker = new Worker(new URL("./reference-worker.ts", import.meta.url), { type: "module" });
  const request: ReferenceRequest = { scene, frame, width: WIDTH, height: HEIGHT };
  return new Promise<ReferenceGrid>((resolve, reject) => {
    worker.onmessage = ({ data }) => data.error ? reject(new Error(data.error)) : resolve(data);
    worker.onerror = (event) => reject(new Error(event.message));
    worker.onmessageerror = () => reject(new Error("Reference worker returned unreadable data"));
    worker.postMessage(request);
  }).finally(() => worker.terminate());
}

function compare(output: Float32Array, truth: ReferenceGrid) {
  let falseHits = 0;
  let falseMisses = 0;
  let unresolved = 0;
  let disjointBrackets = 0;
  let maxBracketGap = 0;
  let max = 0;
  let sum = 0;
  let hitPairs = 0;
  for (let i = 0; i < truth.statuses.length; i++) {
    const status = output[4 * i + 3];
    const expected = truth.statuses[i];
    if (status === TraceStatus.Unresolved) unresolved++;
    if (status === TraceStatus.Unresolved || expected === TraceStatus.Unresolved) continue;
    if (status === TraceStatus.Hit && expected === TraceStatus.Miss) falseHits++;
    if (status === TraceStatus.Miss && expected === TraceStatus.Hit) falseMisses++;
    if (status === TraceStatus.Hit && expected === TraceStatus.Hit) {
      const error = Math.abs(output[4 * i] - truth.distances[i]);
      const gap = Math.max(output[4 * i + 1] - truth.bounds[2 * i + 1], truth.bounds[2 * i] - output[4 * i + 2]);
      if (gap > 0) {
        disjointBrackets++;
        maxBracketGap = Math.max(maxBracketGap, gap);
      }
      max = Math.max(error, max);
      sum += error * error;
      hitPairs++;
    }
  }
  return { falseHits, falseMisses, unresolved, disjointBrackets, maxBracketGap, max, rms: Math.sqrt(sum / hitPairs), hitPairs };
}

const methods = ["quadratic", "slope"] as const;
const timingSamples = 7;
const median = (samples: number[]) => samples.sort((a, b) => a - b)[Math.floor(samples.length / 2)];
const milliseconds = (value: number) => `${value.toFixed(2)} ms`;
const errorValue = (value: number) => value === 0 ? "0" : value.toExponential(2);

async function initialize() {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("WebGPU is unavailable in this browser or graphics configuration.");
  const requiredFeatures: GPUFeatureName[] = adapter.features.has("timestamp-query") ? ["timestamp-query"] : [];
  const device = await adapter.requestDevice({ requiredFeatures });
  const renderer = new WebGPURenderer({ device, canvas, alpha: false, depth: false, antialias: false });
  renderer.setPixelRatio(1);
  renderer.setSize(WIDTH, HEIGHT, false);
  await renderer.init();

  const intersector = await ParticleIntersector.create(device, { width: WIDTH, height: HEIGHT });
  const surface = new ThreeParticlePass(intersector);
  const timer = new FrameTimer(
    intersector, method => surface.render(renderer, method),
    () => (renderer.getContext() as GPUCanvasContext).getCurrentTexture(),
  );
  let lost = false;
  void device.lost.then(info => {
    lost = true;
    run.disabled = camera.disabled = display.disabled = true;
    status.textContent = `The GPU device was lost. ${info.message}`;
  });

  device.addEventListener("uncapturederror", event => {
    status.textContent = event.error.message;
    console.error(event.error.message);
  });

  const draw = () => surface.render(renderer, selected());
  async function benchmark() {
    run.disabled = camera.disabled = display.disabled = true;
    status.textContent = "Tracing the scene and computing the binary64 reference…";
    for (const method of methods) {
      for (const metric of ["intersection", "frame", "disagreements", "max", "rms", "brackets", "unresolved"]) {
        el(`${method}-${metric}`).textContent = "—";
      }
    }
    try {
      const frame = surface.prepare(scene, cameraForView(Number(camera.value)));
      // Attach rejection handling before running the GPU work.
      const truthPromise = reference(frame).then(data => ({ data }), error => ({ error }));
      for (let warmup = 0; warmup < 2; warmup++) {
        for (const method of methods) timer.render(method);
      }
      if (selected() !== "slope") draw();
      await device.queue.onSubmittedWorkDone();
      viewportMessage.hidden = true;

      let samples: Record<TraceMethod, Timing[]>;
      let usingGpuTimestamps: boolean;
      do {
        usingGpuTimestamps = timer.hardwareTimestamps;
        samples = { quadratic: [], slope: [] };
        for (let i = 0; i < timingSamples; i++) {
          for (const method of (i % 2 ? [...methods].reverse() : methods)) {
            samples[method].push(await timer.measure(method));
          }
          if (usingGpuTimestamps !== timer.hardwareTimestamps) break;
        }
      } while (usingGpuTimestamps !== timer.hardwareTimestamps);
      draw();

      const [outputs, verified] = await Promise.all([
        Promise.all(methods.map(method => intersector.readHits(method))),
        truthPromise,
      ]);
      if ("error" in verified) throw verified.error;
      const truth = verified.data;
      let referenceHits = 0, referenceUnresolved = 0;
      for (const result of truth.statuses) {
        if (result === TraceStatus.Hit) referenceHits++;
        if (result === TraceStatus.Unresolved) referenceUnresolved++;
      }
      methods.forEach((method, index) => {
        const stats = compare(outputs[index], truth);
        el(`${method}-intersection`).textContent = milliseconds(median(samples[method].map(s => s.intersection)));
        el(`${method}-frame`).textContent = milliseconds(median(samples[method].map(s => s.frame)));
        el(`${method}-disagreements`).textContent =
          `${formatInt.format(stats.falseHits)} / ${formatInt.format(stats.falseMisses)}`;
        el(`${method}-max`).textContent = stats.hitPairs ? errorValue(stats.max) : "—";
        el(`${method}-rms`).textContent = stats.hitPairs ? errorValue(stats.rms) : "—";
        const brackets = el(`${method}-brackets`);
        brackets.textContent = formatInt.format(stats.disjointBrackets);
        brackets.title = `Maximum separation in world units: ${errorValue(stats.maxBracketGap)}`;
        el(`${method}-unresolved`).textContent = formatInt.format(stats.unresolved);
      });
      el("timing-caption").textContent = timer.hardwareTimestamps
        ? "Median of 7 GPU timings. Full frame spans intersection through Three.js canvas output."
        : "Median of 7 submit-to-completion timings. GPU timestamps are unavailable on this device.";
      status.textContent = `Reference found ${formatInt.format(referenceHits)} hits and ${formatInt.format(referenceUnresolved)} unresolved rays.`;
    } catch (error) {
      status.textContent = error instanceof Error ? error.message : String(error);
      console.error(error);
    } finally {
      if (!lost) run.disabled = camera.disabled = display.disabled = false;
    }
  }

  run.addEventListener("click", () => void benchmark());
  camera.addEventListener("change", () => void benchmark());
  display.addEventListener("change", draw);
  await benchmark();
}

void initialize().catch(error => {
  viewportMessage.textContent = error instanceof Error ? error.message : String(error);
  status.textContent = "Could not initialize the comparison.";
  console.error(error);
});
