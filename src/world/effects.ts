import {
  AdditiveBlending,
  BufferAttribute,
  BufferGeometry,
  CustomBlending,
  DataTexture,
  DstColorFactor,
  DynamicDrawUsage,
  Euler,
  Group,
  InstancedBufferAttribute,
  InstancedMesh,
  LinearFilter,
  LinearMipmapLinearFilter,
  Matrix4,
  Mesh,
  OneMinusSrcAlphaFactor,
  PlaneGeometry,
  Points,
  Quaternion,
  ShaderMaterial,
  Vector3,
} from 'three';
import { fogChunk, lighting, outputChunk } from './lighting';

/** 눈덩이가 부서질 때 흩어지는 입자. 위치는 셰이더가 시간으로 계산한다. */
export class SnowBursts {
  readonly points: Points;
  private readonly origin: BufferAttribute;
  private readonly velocity: BufferAttribute;
  private readonly birth: BufferAttribute;
  private cursor = 0;

  constructor(pointScale: () => number, private readonly capacity = 260) {
    const geometry = new BufferGeometry();
    this.origin = new BufferAttribute(new Float32Array(capacity * 3), 3).setUsage(DynamicDrawUsage);
    this.velocity = new BufferAttribute(new Float32Array(capacity * 3), 3).setUsage(DynamicDrawUsage);
    this.birth = new BufferAttribute(new Float32Array(capacity).fill(-100), 1).setUsage(DynamicDrawUsage);
    geometry.setAttribute('position', this.origin);
    geometry.setAttribute('velocity', this.velocity);
    geometry.setAttribute('birth', this.birth);
    const material = new ShaderMaterial({
      transparent: true,
      depthWrite: false,
      uniforms: { ...lighting, uScale: { value: 1 } },
      vertexShader: /* glsl */ `
attribute vec3 velocity;
attribute float birth;
uniform float uTime, uScale;
varying float vAlpha;
void main() {
  float age = uTime - birth;
  float life = clamp(age / 0.95, 0.0, 1.0);
  vec3 p = position + velocity * age * (1.0 - 0.35 * life) + vec3(0.0, -4.4 * age * age, 0.0);
  vec4 view = viewMatrix * vec4(p, 1.0);
  gl_Position = projectionMatrix * view;
  gl_PointSize = (0.05 + 0.05 * life) * uScale / max(-view.z, 0.1);
  vAlpha = (age < 0.0 || age > 0.95) ? 0.0 : 1.0 - life * life;
  if (vAlpha <= 0.0) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
}`,
      fragmentShader: /* glsl */ `
uniform vec3 uSky, uTree;
varying float vAlpha;
void main() {
  float d = length(gl_PointCoord * 2.0 - 1.0);
  float a = smoothstep(1.0, 0.3, d) * vAlpha;
  if (a < 0.02) discard;
  gl_FragColor = vec4(uSky * 1.6 + uTree * 0.4 + 0.18, a * 0.9);
  ${outputChunk}
}`,
    });
    this.points = new Points(geometry, material);
    this.points.frustumCulled = false;
    this.points.renderOrder = 28;
    this.points.onBeforeRender = () => {
      material.uniforms.uScale.value = pointScale();
    };
  }

  emit(at: Vector3, count: number, spread = 1.7, lift = 1.5): void {
    for (let i = 0; i < count; i++) {
      const slot = this.cursor++ % this.capacity;
      const angle = Math.random() * Math.PI * 2;
      const speed = spread * (0.25 + Math.random() * 0.75);
      this.origin.setXYZ(slot, at.x, at.y, at.z);
      this.velocity.setXYZ(slot, Math.cos(angle) * speed, lift * (0.3 + Math.random()), Math.sin(angle) * speed);
      this.birth.setX(slot, lighting.uTime.value);
    }
    this.origin.needsUpdate = true;
    this.velocity.needsUpdate = true;
    this.birth.needsUpdate = true;
  }
}

/** 두 사람이 함께하는 순간에 떠오르는 작은 하트 */
export class Hearts {
  readonly points: Points;
  private readonly origin: BufferAttribute;
  private readonly seed: BufferAttribute;
  private readonly birth: BufferAttribute;
  private cursor = 0;

  constructor(pointScale: () => number, private readonly capacity = 40) {
    const geometry = new BufferGeometry();
    this.origin = new BufferAttribute(new Float32Array(capacity * 3), 3).setUsage(DynamicDrawUsage);
    this.seed = new BufferAttribute(new Float32Array(capacity).map(() => Math.random()), 1);
    this.birth = new BufferAttribute(new Float32Array(capacity).fill(-100), 1).setUsage(DynamicDrawUsage);
    geometry.setAttribute('position', this.origin);
    geometry.setAttribute('seed', this.seed);
    geometry.setAttribute('birth', this.birth);
    const material = new ShaderMaterial({
      transparent: true,
      depthWrite: false,
      uniforms: { uTime: lighting.uTime, uScale: { value: 1 } },
      vertexShader: /* glsl */ `
attribute float seed, birth;
uniform float uTime, uScale;
varying float vAlpha, vTilt;
void main() {
  float age = uTime - birth;
  float life = age / (1.9 + seed * 0.9);
  vec3 p = position + vec3(0.0, age * (0.3 + seed * 0.18), 0.0);
  vec4 view = viewMatrix * vec4(p, 1.0);
  view.x += sin(age * 2.4 + seed * 40.0) * 0.06;
  gl_Position = projectionMatrix * view;
  gl_PointSize = (0.13 + seed * 0.09) * smoothstep(0.0, 0.16, life) * uScale / max(-view.z, 0.1);
  vAlpha = age < 0.0 ? 0.0 : smoothstep(0.0, 0.1, life) * smoothstep(1.0, 0.55, life);
  vTilt = sin(age * 1.7 + seed * 20.0) * 0.28;
  if (vAlpha <= 0.0) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
}`,
      fragmentShader: /* glsl */ `
varying float vAlpha, vTilt;
void main() {
  vec2 p = (gl_PointCoord * 2.0 - 1.0) * vec2(1.25, -1.25);
  p = mat2(cos(vTilt), sin(vTilt), -sin(vTilt), cos(vTilt)) * p;
  p.y += 0.08;
  float k = dot(p, p) - 1.0;
  float shape = k * k * k - p.x * p.x * p.y * p.y * p.y;
  float a = smoothstep(0.03, -0.03, shape) * vAlpha;
  if (a < 0.02) discard;
  gl_FragColor = vec4(mix(vec3(0.5, 0.006, 0.024), vec3(0.92, 0.075, 0.085), smoothstep(-0.7, 0.7, p.y)), a);
  ${outputChunk}
}`,
    });
    this.points = new Points(geometry, material);
    this.points.frustumCulled = false;
    this.points.renderOrder = 29;
    this.points.onBeforeRender = () => {
      material.uniforms.uScale.value = pointScale();
    };
  }

  /** at의 height 위에서 차례로 떠오른다. */
  emit(at: Vector3, height: number, count = 7): void {
    for (let i = 0; i < count; i++) {
      const slot = this.cursor++ % this.capacity;
      this.origin.setXYZ(slot, at.x + (Math.random() - 0.5) * 0.7, at.y + height + Math.random() * 0.25, at.z + (Math.random() - 0.5) * 0.7);
      this.birth.setX(slot, lighting.uTime.value + i * 0.13);
    }
    this.origin.needsUpdate = true;
    this.birth.needsUpdate = true;
  }
}

const smooth = (from: number, to: number, value: number): number => {
  const t = Math.max(0, Math.min(1, (value - from) / (to - from)));
  return t * t * (3 - 2 * t);
};

/**
 * 눈 자국 그림. 빨강은 눌려서 어두운 부분, 초록은 가장자리에 밀려 올라온 눈을 나타낸다.
 * paint는 왼쪽 위가 (0, 0)인 좌표를 받아서 두 값을 0에서 1 사이로 돌려준다.
 */
function markTexture(paint: (x: number, y: number) => [number, number]): DataTexture {
  const width = 64;
  const height = 128;
  const data = new Uint8Array(width * height * 4);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const [dent, rim] = paint((column + 0.5) / width, 1 - (row + 0.5) / height);
      data.set([dent * 255, rim * 255, 0, 255], (row * width + column) * 4);
    }
  }
  const texture = new DataTexture(data, width, height);
  texture.magFilter = LinearFilter;
  texture.minFilter = LinearMipmapLinearFilter;
  texture.generateMipmaps = true;
  texture.needsUpdate = true;
  return texture;
}

/** 앞코와 뒤꿈치가 이어진 장화 모양 */
const footprint = (x: number, y: number): [number, number] => {
  const across = Math.abs(x - 0.5) * 64;
  const along = y * 128;
  const oval = (center: number, rx: number, ry: number) => (Math.hypot(across / rx, (along - center) / ry) - 1) * rx;
  const waist = Math.max(across - 10, Math.abs(along - 73) - 20);
  const distance = Math.min(oval(44, 15, 27), oval(97, 12, 16), waist);
  const dent = smooth(2.5, -3, distance);
  return [dent, smooth(9, 3, distance) * (1 - dent) * 0.5];
};

/** 눈덩이가 지나간 홈. 앞뒤가 옅어져서 반씩 겹쳐 찍으면 한 줄로 이어진다. */
const groove = (x: number, y: number): [number, number] => {
  const edge = Math.abs(x - 0.5) * 2;
  const fade = Math.sin(y * Math.PI) ** 2;
  return [smooth(0.62, 0, edge) * 0.65 * fade, smooth(1, 0.8, edge) * smooth(0.5, 0.74, edge) * 0.36 * fade];
};

/** 눈 위에 남는 자국. 오래된 것부터 옅어지면서 다시 쓴다. */
export class SnowMarks {
  readonly mesh: InstancedMesh;
  private readonly birth: InstancedBufferAttribute;
  private readonly matrix = new Matrix4();
  private readonly rotation = new Quaternion();
  private readonly euler = new Euler(0, 0, 0, 'YXZ');
  private readonly scale = new Vector3();
  private cursor = 0;

  constructor(
    kind: 'foot' | 'groove',
    private readonly capacity: number,
  ) {
    const geometry = new PlaneGeometry(1, 1).rotateX(-Math.PI / 2);
    this.birth = new InstancedBufferAttribute(new Float32Array(capacity).fill(-1000), 1);
    geometry.setAttribute('birth', this.birth);
    const material = new ShaderMaterial({
      transparent: true,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -4,
      polygonOffsetUnits: -4,
      // 결과 = 바닥 색 x (색 + 1 - 알파). 바닥 밝기에 비례하므로 밝은 곳과 어두운 곳에서 모두 자연스럽다.
      blending: CustomBlending,
      blendSrc: DstColorFactor,
      blendDst: OneMinusSrcAlphaFactor,
      uniforms: { ...lighting, uMap: { value: markTexture(kind === 'foot' ? footprint : groove) } },
      vertexShader: /* glsl */ `
attribute float birth;
uniform float uTime;
varying vec2 vUv;
varying float vFade;
void main() {
  vUv = uv;
  vFade = 1.0 - smoothstep(24.0, 60.0, uTime - birth);
  gl_Position = projectionMatrix * viewMatrix * modelMatrix * instanceMatrix * vec4(position, 1.0);
}`,
      fragmentShader: /* glsl */ `
uniform sampler2D uMap;
varying vec2 vUv;
varying float vFade;
void main() {
  vec4 print = texture2D(uMap, vUv);
  float dent = print.r * 0.62 * vFade;
  float rim = print.g * 0.34 * vFade;
  if (dent + rim < 0.01) discard;
  gl_FragColor = vec4(vec3(0.42, 0.38, 0.5) * dent + rim, dent);
}`,
    });
    this.mesh = new InstancedMesh(geometry, material, capacity);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 8;
    for (let i = 0; i < capacity; i++) this.mesh.setMatrixAt(i, this.matrix.makeScale(0, 0, 0));
  }

  stamp(x: number, y: number, z: number, heading: number, width = 0.15, length = 0.3): void {
    const slot = this.cursor++ % this.capacity;
    this.rotation.setFromEuler(this.euler.set(0, heading, 0));
    this.matrix.compose(new Vector3(x, y + 0.012, z), this.rotation, this.scale.set(width, 1, length));
    this.mesh.setMatrixAt(slot, this.matrix);
    this.birth.setX(slot, lighting.uTime.value);
    this.mesh.instanceMatrix.needsUpdate = true;
    this.birth.needsUpdate = true;
  }
}

const noiseChunk = /* glsl */ `
float hash(vec2 p) { return fract(sin(dot(p, vec2(41.3, 289.1))) * 45758.5453); }
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}`;

/** 모닥불의 불꽃과 불티 */
export function createFire(at: Vector3, pointScale: () => number): Group {
  const group = new Group();
  group.position.copy(at);
  const flame = new Mesh(
    new PlaneGeometry(1.5, 1.6).translate(0, 0.66, 0),
    new ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: AdditiveBlending,
      uniforms: { uTime: lighting.uTime },
      vertexShader: /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  vec3 center = (modelMatrix * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
  vec3 side = normalize(cross(vec3(0.0, 1.0, 0.0), cameraPosition - center));
  vec3 world = center + side * position.x + vec3(0.0, position.y, 0.0);
  gl_Position = projectionMatrix * viewMatrix * vec4(world, 1.0);
}`,
      fragmentShader: /* glsl */ `
uniform float uTime;
varying vec2 vUv;
${noiseChunk}
// 불꽃 한 갈래. at은 밑동의 위치, size는 너비와 높이이다.
float tongue(vec2 p, vec2 at, vec2 size, float seed) {
  p = (p - at) / size;
  if (p.y < 0.0 || p.y > 1.25) return 0.0;
  float rise = uTime * (1.5 + seed * 0.25);
  float n = noise(vec2(p.x * 1.6 + seed * 7.0, p.y * 2.1 - rise)) * 0.62 + noise(vec2(p.x * 4.2 + seed * 3.0, p.y * 4.6 - rise * 1.9)) * 0.38;
  p.x += (n - 0.5) * 1.15 * p.y + sin(uTime * 2.3 + seed * 5.0) * 0.12 * p.y;
  float height = p.y + (n - 0.5) * 0.55;
  float width = (0.42 + 0.95 * height) * pow(max(1.0 - height, 0.0), 0.95);
  return smoothstep(width, width * 0.15, abs(p.x)) * smoothstep(0.0, 0.1, p.y);
}

void main() {
  vec2 p = vec2((vUv.x - 0.5) * 1.5, vUv.y * 1.6);
  float cool = 1.0;
  cool *= 1.0 - tongue(p, vec2(0.0, 0.04), vec2(0.36, 1.12), 0.3) * 0.86;
  cool *= 1.0 - tongue(p, vec2(-0.2, 0.06), vec2(0.25, 0.74), 1.4) * 0.74;
  cool *= 1.0 - tongue(p, vec2(0.21, 0.05), vec2(0.24, 0.82), 2.6) * 0.74;
  cool *= 1.0 - tongue(p, vec2(-0.36, 0.08), vec2(0.16, 0.42), 3.7) * 0.6;
  cool *= 1.0 - tongue(p, vec2(0.37, 0.08), vec2(0.16, 0.46), 4.9) * 0.6;
  float heat = (1.0 - cool) * (1.08 - 0.5 * p.y);
  // 바깥쪽은 붉고 안쪽으로 갈수록 노랗게 밝아진다.
  vec3 color = vec3(1.0, 0.13, 0.015) * smoothstep(0.02, 0.45, heat) * 0.85;
  color += vec3(1.0, 0.42, 0.07) * smoothstep(0.35, 0.85, heat) * 1.1;
  color += vec3(1.0, 0.72, 0.3) * smoothstep(0.74, 1.05, heat) * 1.3;
  gl_FragColor = vec4(color, 1.0);
  ${outputChunk}
}`,
    }),
  );
  flame.frustumCulled = false;
  flame.renderOrder = 22;
  group.add(flame);

  const count = 26;
  const seeds = new Float32Array(count * 3);
  for (let i = 0; i < seeds.length; i++) seeds[i] = Math.random();
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(seeds, 3));
  const material = new ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: AdditiveBlending,
    uniforms: { uTime: lighting.uTime, uScale: { value: 1 } },
    vertexShader: /* glsl */ `
uniform float uTime, uScale;
varying float vLight;
void main() {
  float life = fract(position.x * 7.0 + uTime * (0.24 + position.y * 0.3));
  float angle = position.z * 40.0 + uTime * 0.8;
  vec3 p = vec3(cos(angle), 0.0, sin(angle)) * (0.12 + life * 0.5) + vec3(0.0, 0.3 + life * 2.7, 0.0);
  vec4 view = modelViewMatrix * vec4(p, 1.0);
  gl_Position = projectionMatrix * view;
  gl_PointSize = max(1.5, 0.035 * uScale / max(-view.z, 0.1));
  vLight = (1.0 - life) * (0.6 + 0.4 * sin(uTime * 20.0 + position.y * 50.0));
}`,
    fragmentShader: /* glsl */ `
varying float vLight;
void main() {
  float d = length(gl_PointCoord * 2.0 - 1.0);
  gl_FragColor = vec4(vec3(1.0, 0.5, 0.14) * smoothstep(1.0, 0.0, d) * vLight * 3.0, 1.0);
  ${outputChunk}
}`,
  });
  const sparks = new Points(geometry, material);
  sparks.frustumCulled = false;
  sparks.renderOrder = 23;
  sparks.onBeforeRender = () => {
    material.uniforms.uScale.value = pointScale();
  };
  group.add(sparks);
  return group;
}

/** 놀거리가 있는 곳 위에 떠다니는 금빛 반짝임. 멀리서도 가 볼 만한 곳을 알아볼 수 있게 한다. */
export function createMotes(places: Vector3[], pointScale: () => number): Points {
  const each = 14;
  const positions = new Float32Array(places.length * each * 3);
  const seeds = new Float32Array(places.length * each * 3).map(() => Math.random());
  places.forEach((at, i) => {
    for (let k = 0; k < each; k++) at.toArray(positions, (i * each + k) * 3);
  });
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(positions, 3));
  geometry.setAttribute('seed', new BufferAttribute(seeds, 3));
  const material = new ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: AdditiveBlending,
    uniforms: { uTime: lighting.uTime, uScale: { value: 1 } },
    vertexShader: /* glsl */ `
attribute vec3 seed;
uniform float uTime, uScale;
varying float vLight;
void main() {
  float angle = seed.x * 6.283 + uTime * (0.16 + seed.y * 0.22);
  float rise = fract(seed.z + uTime * 0.07);
  float radius = 0.25 + seed.y * 0.55;
  vec3 p = position + vec3(cos(angle) * radius, 0.7 + rise * 1.5, sin(angle) * radius);
  vec4 view = viewMatrix * vec4(p, 1.0);
  gl_Position = projectionMatrix * view;
  gl_PointSize = clamp((0.15 + seed.x * 0.13) * uScale / max(-view.z, 0.1), 7.0, 80.0);
  vLight = sin(rise * 3.1416) * (0.65 + 0.35 * sin(uTime * 3.0 + seed.y * 30.0)) * smoothstep(1.2, 3.0, -view.z);
}`,
    fragmentShader: /* glsl */ `
varying float vLight;
void main() {
  float d = length(gl_PointCoord * 2.0 - 1.0);
  float light = smoothstep(0.3, 0.0, d) * 2.6 + pow(max(1.0 - d, 0.0), 2.4) * 0.6;
  gl_FragColor = vec4(vec3(1.0, 0.68, 0.27) * light * vLight, 1.0);
  ${outputChunk}
}`,
  });
  const motes = new Points(geometry, material);
  motes.frustumCulled = false;
  motes.renderOrder = 25;
  motes.onBeforeRender = () => {
    material.uniforms.uScale.value = pointScale();
  };
  return motes;
}

/** 굴뚝 연기. 모든 굴뚝을 한 번에 그린다. */
export function createSmoke(chimneys: Vector3[]): InstancedMesh {
  const puffs = 9;
  const count = Math.max(1, chimneys.length * puffs);
  const geometry = new PlaneGeometry(1, 1);
  const origin = new InstancedBufferAttribute(new Float32Array(count * 4), 4);
  chimneys.forEach((at, i) => {
    for (let k = 0; k < puffs; k++) origin.setXYZW(i * puffs + k, at.x, at.y, at.z, (k + i * 0.37) / puffs);
  });
  geometry.setAttribute('origin', origin);
  const mesh = new InstancedMesh(
    geometry,
    new ShaderMaterial({
      transparent: true,
      depthWrite: false,
      uniforms: { ...lighting },
      vertexShader: /* glsl */ `
attribute vec4 origin;
uniform float uTime;
varying vec2 vUv;
varying float vFade, vDist;
void main() {
  float life = fract(origin.w + uTime * 0.065);
  float size = 0.4 + life * 2.4;
  vec3 center = origin.xyz + vec3(life * life * 2.6 + sin(uTime * 0.6 + origin.w * 20.0) * 0.18 * life, life * 4.6, life * 0.8);
  float turn = origin.w * 40.0 + life * 1.5;
  vec2 corner = mat2(cos(turn), sin(turn), -sin(turn), cos(turn)) * position.xy * size;
  vec4 view = viewMatrix * vec4(center, 1.0);
  view.xy += corner;
  gl_Position = projectionMatrix * view;
  vUv = uv * 2.0 - 1.0;
  vFade = smoothstep(0.0, 0.12, life) * (1.0 - life) * (1.0 - life);
  vDist = -view.z;
}`,
      fragmentShader: /* glsl */ `
uniform vec3 uSky, uLamp;
varying vec2 vUv;
varying float vFade, vDist;
${fogChunk}
void main() {
  float a = smoothstep(1.0, 0.0, length(vUv)) * vFade * 0.34;
  if (a < 0.004) discard;
  gl_FragColor = vec4(applyFog(uSky * 1.5 + uLamp * 0.07, vDist), a);
  ${outputChunk}
}`,
    }),
    count,
  );
  mesh.frustumCulled = false;
  mesh.renderOrder = 24;
  mesh.visible = chimneys.length > 0;
  return mesh;
}
