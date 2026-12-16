/// <reference types="@webgpu/types" preserve="true" />

import { binParticles, prepareGeometry, TILE_SIZE, TraceStatus, validateDimensions } from "./geometry.js";
import type { HitResult, ParticleScene, TraceFrame } from "./geometry.js";
import { intersectionWGSL } from "./intersection-wgsl.js";

export type TraceMethod = "quadratic" | "slope";

export interface IntersectorOptions {
  readonly width: number;
  readonly height: number;
  /** Combined window and field-query budget per ray. Exhausted rays are unresolved. */
  readonly stepLimit?: number;
}

interface Path {
  pipeline: GPUComputePipeline;
  texture: GPUTexture;
  bindings?: GPUBindGroup;
}

/** Decode a pixel from tightly packed RGBA32F data returned by readHits. */
export function decodeHit(data: ArrayLike<number>, pixel: number): HitResult {
  const base = pixel * 4;
  const status = data[base + 3];
  if (!Number.isSafeInteger(pixel) || pixel < 0 ||
      (status !== TraceStatus.Miss && status !== TraceStatus.Hit && status !== TraceStatus.Unresolved)) {
    throw new RangeError("Invalid hit pixel");
  }
  return { status, distance: data[base], lower: data[base + 1], upper: data[base + 2] };
}

/** A reusable intersection pass. The caller owns the device and submits command buffers. */
export class ParticleIntersector {
  readonly width: number;
  readonly height: number;
  private readonly parameters: GPUBuffer;
  private readonly stepLimit: number;
  private readonly paths: Record<TraceMethod, Path>;
  private centers?: GPUBuffer;
  private tiles?: GPUBuffer;
  private disposed = false;

  private constructor(
    readonly device: GPUDevice, options: IntersectorOptions,
    quadratic: GPUComputePipeline, slope: GPUComputePipeline,
  ) {
    ({ width: this.width, height: this.height } = options);
    this.stepLimit = options.stepLimit ?? 1536;
    this.parameters = device.createBuffer({
      label: "Raybound frame", size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const target = (pipeline: GPUComputePipeline): Path => ({
      pipeline,
      texture: device.createTexture({
        label: pipeline.label + " hits", size: [this.width, this.height], format: "rgba32float",
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
      }),
    });
    this.paths = { quadratic: target(quadratic), slope: target(slope) };
  }

  static async create(device: GPUDevice, options: IntersectorOptions): Promise<ParticleIntersector> {
    const { width, height, stepLimit = 1536 } = options;
    validateDimensions(width, height);
    if (Math.max(width, height) > device.limits.maxTextureDimension2D ||
        Math.ceil(Math.max(width, height) / TILE_SIZE) > device.limits.maxComputeWorkgroupsPerDimension) {
      throw new RangeError("Image dimensions exceed this GPU's limits");
    }
    if (!Number.isSafeInteger(stepLimit) || stepLimit < 1 || stepLimit > 0xffffffff) {
      throw new RangeError("The step limit must be a positive 32-bit integer");
    }
    const module = device.createShaderModule({ label: "Raybound intersection", code: intersectionWGSL });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter(message => message.type === "error");
    if (errors.length) {
      throw new Error(errors.map(message => `WGSL line ${message.lineNum}: ${message.message}`).join("\n"));
    }
    const compile = (method: TraceMethod, quadratic: boolean) => device.createComputePipelineAsync({
      label: `Raybound ${method}`, layout: "auto",
      compute: { module, entryPoint: "intersect", constants: { quadratic: Number(quadratic) } },
    });
    const [quadratic, slope] = await Promise.all([compile("quadratic", true), compile("slope", false)]);
    return new ParticleIntersector(device, options, quadratic, slope);
  }

  /**
   * Prepare the inputs for both methods. Submit any commands using prior inputs
   * before calling prepare again. Already submitted work is ordered by the GPU queue.
   */
  prepare(scene: ParticleScene, frame: TraceFrame): void {
    if (this.disposed) throw new Error("Raybound intersector has been disposed");
    const limit = Math.min(this.device.limits.maxBufferSize, this.device.limits.maxStorageBufferBindingSize);
    if (scene.centers.length * 16 > limit) throw new RangeError("Particle centers exceed the storage buffer limit");
    const view = prepareGeometry(scene, frame, this.width, this.height);
    const bins = binParticles(view, limit);
    const uniform = new ArrayBuffer(64);
    new Uint32Array(uniform, 0, 4).set([
      this.width, this.height, Math.ceil(this.width / TILE_SIZE), this.stepLimit,
    ]);
    new Float32Array(uniform, 16).set([
      view.x0, view.y0, view.dx, view.dy, view.near, view.far, view.radius, view.tolerance,
    ]);

    new Uint32Array(uniform, 48, 4)[0] = Number(view.cameraDepth);

    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    if (!this.centers || this.centers.size < view.centers.byteLength ||
        !this.tiles || this.tiles.size < bins.byteLength) {
      // WebGPU defers releasing resources used by already submitted work.
      if (!this.centers || this.centers.size < view.centers.byteLength) {
        this.centers?.destroy();
        this.centers = this.device.createBuffer({
          label: "Raybound centers", size: Math.max(16, view.centers.byteLength), usage,
        });
      }
      if (!this.tiles || this.tiles.size < bins.byteLength) {
        this.tiles?.destroy();
        this.tiles = this.device.createBuffer({ label: "Raybound tiles", size: bins.byteLength, usage });
      }
      for (const path of Object.values(this.paths)) {
        path.bindings = this.device.createBindGroup({
          layout: path.pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.parameters } },
            { binding: 1, resource: { buffer: this.centers } },
            { binding: 2, resource: { buffer: this.tiles } },
            { binding: 3, resource: path.texture.createView() },
          ],
        });
      }
    }

    this.device.queue.writeBuffer(this.parameters, 0, uniform);
    if (view.centers.length) this.device.queue.writeBuffer(this.centers, 0, view.centers);
    this.device.queue.writeBuffer(this.tiles, 0, bins);
  }

  /** Encode both broad-phase ray filtering and intersection in one compute pass. */
  encode(encoder: GPUCommandEncoder, method: TraceMethod = "quadratic", timestampWrites?: GPUComputePassTimestampWrites): void {
    if (this.disposed) throw new Error("Raybound intersector has been disposed");
    const path = this.paths[method];
    if (!path.bindings) throw new Error("Prepare a Raybound frame before encoding it");
    const pass = encoder.beginComputePass({ label: path.pipeline.label, timestampWrites });
    pass.setPipeline(path.pipeline);
    pass.setBindGroup(0, path.bindings);
    pass.dispatchWorkgroups(Math.ceil(this.width / TILE_SIZE), Math.ceil(this.height / TILE_SIZE));
    pass.end();
  }

  /** RGBA32F texels contain (distance, lower, upper, status), from the top left. */
  output(method: TraceMethod = "quadratic"): GPUTexture {
    if (this.disposed) throw new Error("Raybound intersector has been disposed");
    return this.paths[method].texture;
  }

  /** Read a previously submitted pass. Readback is optional for GPU rendering. */
  async readHits(method: TraceMethod = "quadratic"): Promise<Float32Array<ArrayBuffer>> {
    const texture = this.output(method);
    const bytesPerRow = Math.ceil(this.width * 16 / 256) * 256;
    const size = bytesPerRow * this.height;
    if (size > this.device.limits.maxBufferSize) throw new RangeError("Readback exceeds the GPU buffer size limit");
    const buffer = this.device.createBuffer({
      label: "Raybound readback", size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
      const encoder = this.device.createCommandEncoder();
      encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow }, [this.width, this.height]);
      this.device.queue.submit([encoder.finish()]);
      await buffer.mapAsync(GPUMapMode.READ);
      const padded = new Float32Array(buffer.getMappedRange());
      const result = new Float32Array(this.width * this.height * 4);
      for (let y = 0; y < this.height; y++) {
        const start = y * bytesPerRow / 4;
        result.set(padded.subarray(start, start + this.width * 4), y * this.width * 4);
      }
      return result;
    } finally {
      buffer.destroy();
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.parameters.destroy();
    this.centers?.destroy();
    this.tiles?.destroy();
    for (const { texture } of Object.values(this.paths)) texture.destroy();
  }
}
