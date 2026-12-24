import type { BufferGeometry, Matrix4, Vector3 } from 'three';

export type Collider =
  | { type: 'circle'; x: number; z: number; r: number }
  | { type: 'box'; x: number; z: number; hx: number; hz: number; ry: number };

const WALK_RADIUS = 32;
const RINK = { x: 21, z: 11, rx: 8.5, rz: 6.5 };

/** 지형 메시를 격자 높이로 바꿔서 매 프레임 광선 검사를 하지 않게 한다. */
export class HeightField {
  private readonly heights: Float32Array;

  constructor(
    private readonly half = 40,
    private readonly cells = 200,
  ) {
    this.heights = new Float32Array((cells + 1) ** 2);
  }

  rasterize(geometry: BufferGeometry, matrix: Matrix4): void {
    const position = geometry.getAttribute('position');
    const index = geometry.getIndex();
    const count = index ? index.count : position.count;
    const e = matrix.elements;
    const read = (i: number): [number, number, number] => {
      const v = index ? index.getX(i) : i;
      const x = position.getX(v);
      const y = position.getY(v);
      const z = position.getZ(v);
      return [e[0] * x + e[4] * y + e[8] * z + e[12], e[1] * x + e[5] * y + e[9] * z + e[13], e[2] * x + e[6] * y + e[10] * z + e[14]];
    };
    for (let i = 0; i < count; i += 3) this.fill(read(i), read(i + 1), read(i + 2));
  }

  private fill(a: [number, number, number], b: [number, number, number], c: [number, number, number]): void {
    const { half, cells, heights } = this;
    const scale = cells / (half * 2);
    const area = (b[0] - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (b[2] - a[2]);
    if (Math.abs(area) < 1e-9) return;
    const grid = (v: number) => (v + half) * scale;
    const minX = Math.max(0, Math.ceil(grid(Math.min(a[0], b[0], c[0]))));
    const maxX = Math.min(cells, Math.floor(grid(Math.max(a[0], b[0], c[0]))));
    const minZ = Math.max(0, Math.ceil(grid(Math.min(a[2], b[2], c[2]))));
    const maxZ = Math.min(cells, Math.floor(grid(Math.max(a[2], b[2], c[2]))));
    for (let gz = minZ; gz <= maxZ; gz++) {
      for (let gx = minX; gx <= maxX; gx++) {
        const x = gx / scale - half;
        const z = gz / scale - half;
        const u = ((x - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (z - a[2])) / area;
        const v = ((b[0] - a[0]) * (z - a[2]) - (x - a[0]) * (b[2] - a[2])) / area;
        if (u < -1e-4 || v < -1e-4 || u + v > 1.0001) continue;
        const at = gz * (cells + 1) + gx;
        heights[at] = Math.max(heights[at], a[1] + (b[1] - a[1]) * u + (c[1] - a[1]) * v);
      }
    }
  }

  at(x: number, z: number): number {
    const { half, cells, heights } = this;
    const scale = cells / (half * 2);
    const gx = Math.min(cells - 1e-3, Math.max(0, (x + half) * scale));
    const gz = Math.min(cells - 1e-3, Math.max(0, (z + half) * scale));
    const ix = Math.floor(gx);
    const iz = Math.floor(gz);
    const fx = gx - ix;
    const fz = gz - iz;
    const row = cells + 1;
    const top = heights[iz * row + ix] * (1 - fx) + heights[iz * row + ix + 1] * fx;
    const bottom = heights[(iz + 1) * row + ix] * (1 - fx) + heights[(iz + 1) * row + ix + 1] * fx;
    return top * (1 - fz) + bottom * fz;
  }
}

export class Terrain {
  constructor(
    private readonly colliders: Collider[],
    private readonly height: HeightField = new HeightField(),
  ) {}

  heightAt(x: number, z: number): number {
    return this.height.at(x, z);
  }

  onIce(x: number, z: number): boolean {
    return ((x - RINK.x) / RINK.rx) ** 2 + ((z - RINK.z) / RINK.rz) ** 2 < 1;
  }

  /** 반지름이 radius인 원이 장애물과 겹치면 바깥으로 밀어낸다. */
  resolve(position: Vector3, radius: number): void {
    for (const collider of this.colliders) {
      const dx = position.x - collider.x;
      const dz = position.z - collider.z;
      if (collider.type === 'circle') {
        const distance = Math.hypot(dx, dz);
        const reach = collider.r + radius;
        if (distance >= reach) continue;
        const scale = distance > 1e-5 ? reach / distance : 0;
        position.x = collider.x + (scale ? dx * scale : reach);
        position.z = collider.z + (scale ? dz * scale : 0);
        continue;
      }
      const cos = Math.cos(collider.ry);
      const sin = Math.sin(collider.ry);
      let lx = dx * cos - dz * sin;
      let lz = dx * sin + dz * cos;
      const nearX = Math.max(-collider.hx, Math.min(collider.hx, lx));
      const nearZ = Math.max(-collider.hz, Math.min(collider.hz, lz));
      const gapX = lx - nearX;
      const gapZ = lz - nearZ;
      const gap = Math.hypot(gapX, gapZ);
      if (gap >= radius) continue;
      if (gap > 1e-5) {
        lx = nearX + (gapX / gap) * radius;
        lz = nearZ + (gapZ / gap) * radius;
      } else if (collider.hx - Math.abs(lx) < collider.hz - Math.abs(lz)) {
        lx = Math.sign(lx || 1) * (collider.hx + radius);
      } else {
        lz = Math.sign(lz || 1) * (collider.hz + radius);
      }
      position.x = collider.x + lx * cos + lz * sin;
      position.z = collider.z - lx * sin + lz * cos;
    }
    const fromCenter = Math.hypot(position.x, position.z);
    if (fromCenter > WALK_RADIUS) {
      position.x *= WALK_RADIUS / fromCenter;
      position.z *= WALK_RADIUS / fromCenter;
    }
  }

  /** 카메라가 건물 안으로 들어가지 않도록 목표 지점에서 갈 수 있는 거리의 비율을 구한다. */
  clearance(fromX: number, fromZ: number, toX: number, toZ: number, margin: number): number {
    const steps = 10;
    for (let i = 2; i <= steps; i++) {
      const t = i / steps;
      if (this.blocked(fromX + (toX - fromX) * t, fromZ + (toZ - fromZ) * t, margin)) return (i - 1) / steps;
    }
    return 1;
  }

  private blocked(x: number, z: number, margin: number): boolean {
    return this.colliders.some((collider) => {
      const dx = x - collider.x;
      const dz = z - collider.z;
      if (collider.type === 'circle') return collider.r > 1 && Math.hypot(dx, dz) < collider.r + margin;
      const cos = Math.cos(collider.ry);
      const sin = Math.sin(collider.ry);
      return (
        Math.min(collider.hx, collider.hz) > 1 &&
        Math.abs(dx * cos - dz * sin) < collider.hx + margin &&
        Math.abs(dx * sin + dz * cos) < collider.hz + margin
      );
    });
  }
}
