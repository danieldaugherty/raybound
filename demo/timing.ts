import type { ParticleIntersector, TraceMethod } from "../src/index.js";

export interface Timing {
  intersection: number;
  frame: number;
}

export class FrameTimer {
  private readonly clock?: {
    queries: GPUQuerySet;
    resolve: GPUBuffer;
    read: GPUBuffer;
    pixel: GPUBuffer;
    pipeline: GPUComputePipeline;
    binding: GPUBindGroup;
  };
  private timestamps: boolean;

  constructor(
    readonly intersector: ParticleIntersector,
    private readonly draw: (method: TraceMethod) => void,
    private readonly getFrameTexture: () => GPUTexture,
  ) {
    const { device } = intersector;
    this.timestamps = device.features.has("timestamp-query");
    if (this.timestamps) {
      const queries = device.createQuerySet({ type: "timestamp", count: 3 });
      const resolve = device.createBuffer({ size: 24, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
      const read = device.createBuffer({ size: 24, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const pixel = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE });
      const module = device.createShaderModule({ code: `
        @group(0) @binding(0) var<storage, read_write> pixel: u32;
        @compute @workgroup_size(1) fn main() { pixel ^= 1u; }
      ` });
      const pipeline = device.createComputePipeline({ layout: "auto", compute: { module } });
      const binding = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: pixel } }],
      });
      this.clock = { queries, resolve, read, pixel, pipeline, binding };
    }
  }

  get hardwareTimestamps(): boolean {
    return this.timestamps;
  }

  private submitIntersection(method: TraceMethod, timestampWrites?: GPUComputePassTimestampWrites): void {
    const { device } = this.intersector;
    const encoder = device.createCommandEncoder();
    this.intersector.encode(encoder, method, timestampWrites);
    device.queue.submit([encoder.finish()]);
  }

  render(method: TraceMethod): void {
    this.submitIntersection(method);
    this.draw(method);
  }

  private async measureGpu(method: TraceMethod, clock: NonNullable<FrameTimer["clock"]>): Promise<Timing | undefined> {
    const { device } = this.intersector;
    this.submitIntersection(method, {
      querySet: clock.queries, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1,
    });
    this.draw(method);

    // Make the final timestamp depend on the canvas output, including the color pass.
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture: this.getFrameTexture() }, { buffer: clock.pixel }, [1, 1]);
    const marker = encoder.beginComputePass({
      timestampWrites: { querySet: clock.queries, endOfPassWriteIndex: 2 },
    });
    marker.setPipeline(clock.pipeline);
    marker.setBindGroup(0, clock.binding);
    marker.dispatchWorkgroups(1);
    marker.end();
    encoder.resolveQuerySet(clock.queries, 0, 3, clock.resolve, 0);
    encoder.copyBufferToBuffer(clock.resolve, 0, clock.read, 0, 24);
    device.queue.submit([encoder.finish()]);

    await clock.read.mapAsync(GPUMapMode.READ);
    try {
      const [start, intersection, frame] = new BigUint64Array(clock.read.getMappedRange());
      if (intersection < start || frame < intersection || frame === 0n) return;
      return { intersection: Number(intersection - start) / 1e6, frame: Number(frame - start) / 1e6 };
    } finally {
      clock.read.unmap();
    }
  }

  async measure(method: TraceMethod): Promise<Timing> {
    if (this.timestamps && this.clock) {
      const times = await this.measureGpu(method, this.clock);
      if (times) return times;
      this.timestamps = false;
    }

    const { device } = this.intersector;
    const start = performance.now();
    this.submitIntersection(method);
    await device.queue.onSubmittedWorkDone();
    const intersection = performance.now() - start;

    const frameStart = performance.now();
    this.render(method);
    await device.queue.onSubmittedWorkDone();
    return { intersection, frame: performance.now() - frameStart };
  }
}
