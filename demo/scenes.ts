import { PerspectiveCamera } from "three";
import type { ParticleScene, Vec3 } from "../src/index.js";

export const WIDTH = 480;
export const HEIGHT = 360;

export function interlacedRings(): ParticleScene {
  const centers: Vec3[] = [];
  for (let i = 0; i < 240; i++) {
    const t = 2 * Math.PI * i / 240;
    const r = 2.8 + 1.16 * Math.cos(3 * t);
    centers.push([r * Math.cos(2 * t), r * Math.sin(2 * t), 1.22 * Math.sin(3 * t)]);
  }
  for (let i = 0; i < 86; i++) {
    const t = 2 * Math.PI * i / 86;
    centers.push([1.75 * Math.cos(t), 0.7 * Math.cos(2 * t), 1.85 * Math.sin(t)]);
  }
  return { centers, radius: 0.52 };
}

const views: Vec3[] = [[1, 0.4, 14], [8.4, 5.4, 10], [12, 4.9, 3]];

export function cameraForView(index: number): PerspectiveCamera {
  const camera = new PerspectiveCamera(39, WIDTH / HEIGHT, 0.1, 36);
  camera.position.set(...views[index]);
  camera.lookAt(0, 0, 0);
  return camera;
}
