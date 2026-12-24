import {
  BoxGeometry,
  BufferAttribute,
  BufferGeometry,
  Color,
  Float32BufferAttribute,
  Group,
  InstancedMesh,
  LatheGeometry,
  Matrix4,
  Mesh,
  MeshStandardMaterial,
  Points,
  Quaternion,
  ShaderMaterial,
  TorusGeometry,
  Vector2,
  Vector3,
} from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import type { OrnamentKind, Ornaments } from '../net/messages';
import { lighting, outputChunk } from './lighting';
import type { TreeAnchors } from './tree';

export const ornamentColors = ['#b3202c', '#e0a23a', '#7fb4d8', '#f1ece4', '#2f7d55', '#d97a86'] as const;

export const ornamentKinds: OrnamentKind[] = ['bauble', 'snowflake', 'bell'];

/** 3D Builds에서 만든 모양. 없는 종류는 기본 모양을 쓴다. */
export type OrnamentShapes = Partial<Record<OrnamentKind, BufferGeometry>>;

const POP_SECONDS = 0.55;

function plain(geometry: BufferGeometry, shade = 1): BufferGeometry {
  const result = geometry.index ? geometry.toNonIndexed() : geometry;
  result.deleteAttribute('uv');
  const count = result.getAttribute('position').count;
  result.setAttribute('color', new Float32BufferAttribute(new Float32Array(count * 3).fill(shade), 3));
  return result;
}

const lathe = (points: [number, number][], segments: number) => new LatheGeometry(points.map(([x, y]) => new Vector2(x, y)), segments);

const ring = () => plain(new TorusGeometry(0.014, 0.004, 5, 10).translate(0, 0.128, 0), 0.8);

/** 3D Builds에서 만든 모델이 없을 때 쓰는 기본 모양. 원점은 장식의 중심이다. */
const fallback: Record<OrnamentKind, () => BufferGeometry> = {
  bauble() {
    const body = lathe(
      Array.from({ length: 13 }, (_, i) => {
        const angle = (i / 12) * Math.PI;
        return [Math.sin(angle) * 0.1, -Math.cos(angle) * 0.1] as [number, number];
      }),
      20,
    );
    return mergeGeometries([plain(body), plain(lathe([[0.027, 0.092], [0.027, 0.116], [0, 0.118]], 10), 0.55), ring()]);
  },
  bell() {
    const body = lathe([[0.105, -0.1], [0.098, -0.088], [0.078, -0.03], [0.066, 0.03], [0.046, 0.082], [0, 0.104]], 18);
    const inside = lathe([[0, 0.09], [0.06, 0.02], [0.1, -0.1]], 14);
    const clapper = lathe([[0, -0.122], [0.022, -0.106], [0.014, -0.08], [0, -0.07]], 8);
    return mergeGeometries([plain(body), plain(inside, 0.35), plain(clapper, 0.6), ring()]);
  },
  snowflake() {
    const parts: BufferGeometry[] = [];
    for (let arm = 0; arm < 6; arm++) {
      const turn = new Matrix4().makeRotationZ((arm * Math.PI) / 3);
      parts.push(plain(new BoxGeometry(0.013, 0.125, 0.013).translate(0, 0.0625, 0).applyMatrix4(turn)));
      for (const [height, length] of [[0.056, 0.05], [0.09, 0.036]]) {
        for (const side of [-1, 1]) {
          const branch = new BoxGeometry(0.01, length, 0.011).translate(0, length / 2, 0);
          branch.applyMatrix4(new Matrix4().makeRotationZ(side * 0.95)).translate(0, height, 0).applyMatrix4(turn);
          parts.push(plain(branch));
        }
      }
    }
    return mergeGeometries([...parts, ring()]);
  },
};

const materials: Record<OrnamentKind, () => MeshStandardMaterial> = {
  bauble: () => new MeshStandardMaterial({ vertexColors: true, metalness: 0.78, roughness: 0.17 }),
  bell: () => new MeshStandardMaterial({ vertexColors: true, metalness: 0.92, roughness: 0.24 }),
  snowflake: () => new MeshStandardMaterial({ vertexColors: true, metalness: 0.35, roughness: 0.3 }),
};

/** 장식을 달 수 있는 빈 가지를 은은한 점으로 표시한다. */
export class AnchorDots {
  readonly points: Points;
  private readonly free: BufferAttribute;

  constructor(anchors: TreeAnchors['ornaments'], pointScale: () => number) {
    const geometry = new BufferGeometry();
    geometry.setAttribute('position', new Float32BufferAttribute(anchors.flatMap(([x, y, z, nx, ny, nz]) => [x + nx * 0.12, y + ny * 0.12, z + nz * 0.12]), 3));
    geometry.setAttribute('facing', new Float32BufferAttribute(anchors.flatMap(([, , , nx, ny, nz]) => [nx, ny, nz]), 3));
    this.free = new BufferAttribute(new Float32Array(anchors.length).fill(1), 1);
    geometry.setAttribute('free', this.free);
    const material = new ShaderMaterial({
      transparent: true,
      depthWrite: false,
      depthTest: false,
      uniforms: { uTime: lighting.uTime, uScale: { value: 1 } },
      vertexShader: /* glsl */ `
attribute vec3 facing;
attribute float free;
uniform float uTime, uScale;
varying float vAlpha;
void main() {
  vec4 view = viewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * view;
  vec3 toCamera = normalize(cameraPosition - position);
  float front = smoothstep(0.3, 0.62, dot(toCamera, normalize(facing)));
  float pulse = 0.8 + 0.2 * sin(uTime * 2.4 + position.y * 3.0 + position.x * 2.0);
  vAlpha = front * free * pulse;
  gl_PointSize = 0.13 * uScale / max(-view.z, 0.1);
  if (vAlpha < 0.02) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
}`,
      fragmentShader: /* glsl */ `
varying float vAlpha;
void main() {
  float d = length(gl_PointCoord * 2.0 - 1.0);
  float ring = smoothstep(0.1, 0.0, abs(d - 0.82) - 0.02);
  float center = smoothstep(0.34, 0.2, d);
  float a = max(ring * 0.55, center * 0.95) * vAlpha;
  if (a < 0.02) discard;
  gl_FragColor = vec4(1.3, 0.92, 0.55, a);
  ${outputChunk}
}`,
    });
    this.points = new Points(geometry, material);
    this.points.frustumCulled = false;
    this.points.renderOrder = 40;
    this.points.visible = false;
    this.points.onBeforeRender = () => {
      material.uniforms.uScale.value = pointScale();
    };
  }

  setTaken(ornaments: Ornaments): void {
    for (let i = 0; i < this.free.count; i++) this.free.setX(i, String(i) in ornaments ? 0 : 1);
    this.free.needsUpdate = true;
  }
}

/** 선반에 놓을 장식을 만든다. 원점이 가운데이고 크기는 실제와 같다. */
export function createOrnamentSample(kind: OrnamentKind, color: string, shapes: OrnamentShapes): Mesh {
  const material = materials[kind]();
  material.color.set(color);
  return new Mesh(shapes[kind] ?? fallback[kind](), material);
}

export class OrnamentSet {
  readonly group = new Group();
  private readonly meshes: Record<OrnamentKind, InstancedMesh>;
  private readonly slots = new Map<string, { kind: OrnamentKind; index: number; age: number }>();
  private readonly matrix = new Matrix4();
  private readonly quaternion = new Quaternion();
  private readonly up = new Vector3(0, 1, 0);
  private readonly scale = new Vector3();
  private readonly position = new Vector3();

  constructor(
    private readonly anchors: TreeAnchors['ornaments'],
    readonly shapes: OrnamentShapes = {},
  ) {
    const build = (kind: OrnamentKind) => {
      const mesh = new InstancedMesh(shapes[kind] ?? fallback[kind](), materials[kind](), anchors.length);
      mesh.count = 0;
      mesh.frustumCulled = false;
      this.group.add(mesh);
      return mesh;
    };
    this.meshes = { bauble: build('bauble'), snowflake: build('snowflake'), bell: build('bell') };
  }

  /** 목록 전체를 다시 배치한다. 새로 달린 장식만 튀어나오는 움직임을 준다. */
  sync(ornaments: Ornaments, animate = true): string[] {
    const added = Object.keys(ornaments).filter((id) => !this.slots.has(id));
    const ages = new Map([...this.slots].map(([id, slot]) => [id, slot.age]));
    this.slots.clear();
    for (const kind of ornamentKinds) this.meshes[kind].count = 0;
    const color = new Color();
    for (const [id, [kind, colorIndex]] of Object.entries(ornaments)) {
      const mesh = this.meshes[kind];
      if (!mesh || !this.anchors[Number(id)]) continue;
      const index = mesh.count++;
      this.slots.set(id, { kind, index, age: ages.get(id) ?? (animate ? 0 : POP_SECONDS) });
      mesh.setColorAt(index, color.set(ornamentColors[colorIndex] ?? ornamentColors[0]));
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
      this.place(id);
    }
    return added;
  }

  update(dt: number): void {
    for (const [id, slot] of this.slots) {
      if (slot.age >= POP_SECONDS) continue;
      slot.age = Math.min(POP_SECONDS, slot.age + dt);
      this.place(id);
    }
  }

  worldPosition(id: string, target: Vector3): Vector3 {
    const [x, y, z, nx, ny, nz] = this.anchors[Number(id)];
    return target.set(x + nx * 0.07, y + ny * 0.07 - 0.1, z + nz * 0.07);
  }

  private place(id: string): void {
    const slot = this.slots.get(id);
    if (!slot) return;
    const [, , , nx, , nz] = this.anchors[Number(id)];
    const t = slot.age / POP_SECONDS;
    const pop = t >= 1 ? 1 : 1 - Math.cos(t * Math.PI * 2.2) * Math.exp(-t * 4.5);
    this.quaternion.setFromAxisAngle(this.up, Math.atan2(nx, nz) + ((Number(id) * 1.7) % 0.9) - 0.45);
    this.matrix.compose(this.worldPosition(id, this.position), this.quaternion, this.scale.setScalar(Math.max(0.001, pop)));
    const mesh = this.meshes[slot.kind];
    mesh.setMatrixAt(slot.index, this.matrix);
    mesh.instanceMatrix.needsUpdate = true;
  }
}
