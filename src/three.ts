/// <reference types="@webgpu/types" preserve="true" />

import { ExternalTexture, FloatType, NearestFilter, Vector3, Vector4 } from "three";
import type { PerspectiveCamera, Points } from "three";
import { NodeMaterial, QuadMesh } from "three/webgpu";
import type { WebGPURenderer } from "three/webgpu";
import { Fn, If, clamp, cross, dot, float, ivec2, normalize, pow, screenUV, textureLoad, uniform, vec2, vec3, vec4 } from "three/tsl";
import type { ParticleScene, PinholeCamera, TraceFrame, Vec3 } from "./geometry.js";
import type { ParticleIntersector, TraceMethod } from "./intersector.js";

const tuple = (v: Vector3): Vec3 => [v.x, v.y, v.z];

/** Convert the active perspective projection, including zoom and view offset. */
export function cameraFromThree(camera: PerspectiveCamera): PinholeCamera {
  camera.updateWorldMatrix(true, false);
  const m = camera.projectionMatrix.elements;
  const rotation = camera.getWorldQuaternion(camera.quaternion.clone());
  const axis = (x: number, y: number, z: number) => tuple(new Vector3(x, y, z).applyQuaternion(rotation));
  return {
    position: tuple(camera.getWorldPosition(new Vector3())),
    right: axis(1, 0, 0),
    up: axis(0, 1, 0),
    forward: axis(0, 0, -1),
    left: (m[8] - 1) / m[0],
    rightEdge: (m[8] + 1) / m[0],
    bottom: (m[9] - 1) / m[5],
    top: (m[9] + 1) / m[5],
  };
}

/** Use the positions in a Three.js Points object as centers with a world-space radius. */
export function particlesFromThree(points: Points, radius: number): ParticleScene {
  points.updateWorldMatrix(true, false);
  const positions = points.geometry.getAttribute("position");
  if (!positions || positions.itemSize < 3) throw new TypeError("Points must have three-component positions");
  const scratch = new Vector3();
  const centers: Vec3[] = [];
  for (let i = 0; i < positions.count; i++) {
    scratch.fromBufferAttribute(positions, i).applyMatrix4(points.matrixWorld);
    centers.push(tuple(scratch));
  }
  return { centers, radius };
}

interface Surface {
  material: NodeMaterial;
  texture: ExternalTexture;
}

/**
 * A Three.js fullscreen render pass for a Raybound hit texture. The intersector
 * and initialized WebGPURenderer must share a GPUDevice. This pass owns its
 * Three.js materials and wrappers. The intersector owns the native textures.
 */
export class ThreeParticlePass {
  private readonly slopes = uniform(new Vector4());
  private readonly radius = uniform(1);
  private readonly surfaces: Record<TraceMethod, Surface>;
  private readonly quad: QuadMesh;

  constructor(readonly intersector: ParticleIntersector) {
    const makeSurface = (method: TraceMethod): Surface => {
      const texture = new ExternalTexture(intersector.output(method));
      texture.type = FloatType;
      texture.minFilter = NearestFilter;
      texture.magFilter = NearestFilter;
      texture.generateMipmaps = false;
      texture.needsUpdate = true;

      const size = vec2(intersector.width, intersector.height);
      const pixel = clamp(screenUV.mul(size).floor(), vec2(0), size.sub(1));
      const load = (p: typeof pixel) => textureLoad(texture, ivec2(clamp(p, vec2(0), size.sub(1))));
      const direction = (p: typeof pixel) => {
        const uv = p.add(0.5).div(size);
        return normalize(vec3(this.slopes.xy.add(uv.mul(this.slopes.zw)), 1));
      };

      const material = new NodeMaterial();
      material.depthTest = false;
      material.depthWrite = false;
      material.fragmentNode = Fn(() => {
        const sample = load(pixel).toVar();
        const uv = pixel.add(0.5).div(size);
        const glow = pow(clamp(float(1).sub(uv.sub(vec2(0.5)).length().mul(1.55)), 0, 1), 2);
        const color = vec3(0.008, 0.014, 0.024).add(vec3(0.014, 0.032, 0.044).mul(glow)).toVar();

        If(sample.w.equal(1), () => {
          const position = direction(pixel).mul(sample.x).toVar();
          const tangent = (offset: typeof pixel) => {
            const p = pixel.add(offset);
            const next = load(p).toVar();
            const valid = next.w.equal(1).and(next.x.sub(sample.x).abs().lessThan(this.radius));
            const depth = valid.select(next.x, sample.x);
            return direction(p).mul(depth).sub(position);
          };
          const tx = tangent(vec2(1, 0)).sub(tangent(vec2(-1, 0)));
          const ty = tangent(vec2(0, 1)).sub(tangent(vec2(0, -1)));
          const rawNormal = cross(tx, ty).toVar();
          const eye = direction(pixel).negate();
          const normal = normalize(rawNormal.add(eye.mul(1e-12))).toVar();
          normal.mulAssign(dot(normal, eye).lessThan(0).select(-1, 1));

          const light = normalize(vec3(-0.5, 0.75, -0.6));
          const diffuse = dot(normal, light).max(0);
          const fresnel = pow(float(1).sub(dot(normal, eye).max(0)), 3);
          const specular = pow(dot(normal, normalize(light.add(eye))).max(0), 38);
          color.assign(vec3(0.04, 0.36, 0.30).mul(diffuse.mul(0.9).add(0.13))
            .add(vec3(0.13, 0.24, 0.38).mul(fresnel))
            .add(vec3(0.46, 0.64, 0.59).mul(specular)));
        }).ElseIf(sample.w.equal(2), () => {
          color.assign(vec3(0.9, 0.26, 0.035));
        });

        return vec4(color, 1);
      })();
      return { texture, material };
    };

    this.surfaces = { quadratic: makeSurface("quadratic"), slope: makeSurface("slope") };
    this.quad = new QuadMesh(this.surfaces.quadratic.material);
  }

  /** Prepare inputs from a Three.js camera and use its near and far planes by default. */
  prepare(
    scene: ParticleScene, camera: PerspectiveCamera,
    options: Partial<Pick<TraceFrame, "near" | "far" | "clip" | "tolerance">> = {},
  ): TraceFrame {
    const pinhole = cameraFromThree(camera);
    const frame: TraceFrame = { camera: pinhole, clip: "camera-depth", near: camera.near, far: camera.far, ...options };
    this.intersector.prepare(scene, frame);
    this.slopes.value.set(pinhole.left, pinhole.top, pinhole.rightEdge - pinhole.left, pinhole.bottom - pinhole.top);
    this.radius.value = scene.radius;
    return frame;
  }

  /** Draw the selected output after its intersection commands have been submitted. */
  render(renderer: WebGPURenderer, method: TraceMethod = "quadratic"): void {
    this.quad.material = this.surfaces[method].material;
    this.quad.render(renderer);
  }

  dispose(): void {
    for (const { material, texture } of Object.values(this.surfaces)) {
      material.dispose();
      texture.dispose();
    }
  }
}
