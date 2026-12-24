import {
  AdditiveBlending,
  BufferAttribute,
  BufferGeometry,
  Color,
  DoubleSide,
  FrontSide,
  Group,
  Mesh,
  Points,
  ShaderMaterial,
  Vector2,
  Vector3,
  type MeshStandardMaterial,
  type Texture,
} from 'three';
import type { GLTF } from 'three/addons/loaders/GLTFLoader.js';
import type { Quality } from '../core/quality';
import { fogChunk, lighting, outputChunk } from './lighting';
import { StarTopper } from './star';

export interface TreeAnchors {
  topper: [number, number, number];
  /** [x, y, z, nx, ny, nz] */
  ornaments: number[][];
  lights: [number, number, number][];
}

export type LightMode = 'warm' | 'color' | 'twinkle';

const HEIGHT = 12;
const LOD_DISTANCE = 26;

const normalMapChunk = /* glsl */ `
vec3 bumpNormal(vec3 N, vec3 position, vec2 uv, vec3 sampled) {
  vec3 dp1 = dFdx(position);
  vec3 dp2 = dFdy(position);
  vec2 duv1 = dFdx(uv);
  vec2 duv2 = dFdy(uv);
  vec3 dp2perp = cross(dp2, N);
  vec3 dp1perp = cross(N, dp1);
  vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
  vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
  float scale = inversesqrt(max(max(dot(T, T), dot(B, B)), 1e-12));
  vec3 n = sampled * 2.0 - 1.0;
  return normalize(T * scale * n.x + B * scale * n.y + N * n.z);
}`;

function barkMaterial(source: MeshStandardMaterial, options: { cutout: boolean; bulbs: boolean; coverage: boolean }): ShaderMaterial {
  const map = source.map as Texture<{ width: number; height: number }>;
  return new ShaderMaterial({
    side: options.cutout ? DoubleSide : FrontSide,
    alphaToCoverage: options.cutout && options.coverage,
    defines: {
      ...(options.cutout ? { CUTOUT: '' } : {}),
      ...(options.bulbs ? { BULBS: '' } : {}),
    },
    uniforms: {
      ...lighting,
      uMap: { value: map },
      uNormalMap: { value: source.normalMap },
      uMapSize: { value: new Vector2(map.image.width, map.image.height) },
    },
    vertexShader: /* glsl */ `
#ifdef CUTOUT
attribute vec4 color;
#endif
#ifdef BULBS
attribute vec3 _bulb;
varying vec3 vBulb;
#endif
uniform float uTime, uReveal;
varying vec2 vUv;
varying vec3 vNormal, vWorld;
varying vec4 vColor;
void main() {
  vec4 world = modelMatrix * vec4(position, 1.0);
  vColor = vec4(1.0, 0.0, 0.0, 0.0);
#ifdef CUTOUT
  vColor = color;
  float gust = sin(uTime * 0.7 + world.x * 0.35 + world.z * 0.25) * 0.5 + 0.5;
  vec2 swing = vec2(sin(uTime * 1.9 + color.a * 6.283 + world.y), cos(uTime * 1.6 + color.a * 5.1 + world.y * 1.3));
  world.xyz += vec3(swing.x, -abs(swing.y) * 0.35, swing.y) * color.b * (0.012 + 0.03 * gust);
#endif
#ifdef BULBS
  float lit = smoothstep(-0.04, 0.04, uReveal * 1.08 - 0.04 - world.y / ${HEIGHT.toFixed(1)});
  vBulb = _bulb * lit;
#endif
  vUv = uv;
  vNormal = mat3(modelMatrix) * normal;
  vWorld = world.xyz;
  gl_Position = projectionMatrix * viewMatrix * world;
}`,
    fragmentShader: /* glsl */ `
uniform sampler2D uMap, uNormalMap;
uniform vec2 uMapSize;
uniform vec3 uSky, uMoon, uMoonDir, uLamp, uTree;
uniform vec3 uBulbs[3];
varying vec2 vUv;
varying vec3 vNormal, vWorld;
varying vec4 vColor;
#ifdef BULBS
varying vec3 vBulb;
#endif
${fogChunk}
${normalMapChunk}
void main() {
  vec4 tex = texture2D(uMap, vUv);
  float alpha = 1.0;
#ifdef CUTOUT
  vec2 texel = vUv * uMapSize;
  vec2 ddx = dFdx(texel);
  vec2 ddy = dFdy(texel);
  float level = max(0.0, 0.5 * log2(max(dot(ddx, ddx), dot(ddy, ddy))));
  #ifdef ALPHA_TO_COVERAGE
    float edge = clamp((tex.a - 0.5) / max(fwidth(tex.a), 1e-4) + 0.5, 0.0, 1.0);
    alpha = mix(edge, min(tex.a * 1.2, 1.0), smoothstep(0.2, 1.4, level));
    if (alpha < 0.08) discard;
  #else
    alpha = tex.a * (1.0 + max(level - 1.0, 0.0) * 0.25);
    if (alpha < 0.5) discard;
    alpha = 1.0;
  #endif
#endif
  vec3 base = normalize(vNormal);
  if (!gl_FrontFacing) base = -base;
  vec3 N = bumpNormal(base, vWorld, vUv, texture2D(uNormalMap, vUv).xyz);
  float open = vColor.r;
  vec3 albedo = tex.rgb;
#ifdef CUTOUT
  float frost = smoothstep(0.3, 0.95, vColor.g * (0.62 + 0.5 * max(N.y, 0.0))) * 0.6;
  albedo = mix(albedo, vec3(0.78, 0.8, 0.86), frost);
#endif
  vec3 light = uSky * (0.18 + 0.82 * open) * (0.62 + 0.38 * N.y);
  light += uMoon * max(dot(N, uMoonDir) * 0.7 + 0.3, 0.0) * open;
  vec3 outward = normalize(vec3(vWorld.x, 0.0, vWorld.z) + 1e-4);
  float low = 1.0 - smoothstep(0.5, 7.0, vWorld.y);
  light += uLamp * low * (0.16 + 0.12 * dot(N, outward)) * open;
#ifdef BULBS
  vec3 bulbs = uBulbs[0] * vBulb.x + uBulbs[1] * vBulb.y + uBulbs[2] * vBulb.z;
  // 전구 바로 옆의 눈이 하얗게 날아가지 않도록 밝은 부분만 누른다.
  bulbs = bulbs / (1.0 + 0.75 * max(bulbs.r, max(bulbs.g, bulbs.b)));
  light += bulbs;
  vec3 color = albedo * light + albedo * albedo * bulbs * 0.5;
#else
  light += uTree * 0.32;
  vec3 color = albedo * light;
#endif
  color = applyFog(color, length(cameraPosition - vWorld));
  gl_FragColor = vec4(color, alpha);
  ${outputChunk}
}`,
  });
}

function createBulbs(lights: TreeAnchors['lights'], pointScale: () => number): Points {
  const positions = new Float32Array(lights.flat());
  const seeds = new Float32Array(lights.length * 2);
  lights.forEach((_, i) => {
    seeds[i * 2] = i % 3;
    seeds[i * 2 + 1] = Math.random();
  });
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(positions, 3));
  geometry.setAttribute('seed', new BufferAttribute(seeds, 2));
  const material = new ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: AdditiveBlending,
    uniforms: { ...lighting, uScale: { value: 1 } },
    vertexShader: /* glsl */ `
attribute vec2 seed;
uniform float uTime, uScale, uReveal;
uniform vec3 uBulbs[3];
varying vec3 vLight;
void main() {
  vec4 world = modelMatrix * vec4(position, 1.0);
  vec3 toCamera = normalize(cameraPosition - world.xyz);
  vec4 view = viewMatrix * vec4(world.xyz + toCamera * 0.05, 1.0);
  gl_Position = projectionMatrix * view;
  float size = 0.34 * uScale / max(-view.z, 0.1);
  gl_PointSize = clamp(size, 5.0, 120.0);
  int group = int(seed.x + 0.5);
  vec3 tint = group == 0 ? uBulbs[0] : group == 1 ? uBulbs[1] : uBulbs[2];
  float lit = smoothstep(-0.01, 0.01, uReveal * 1.02 - 0.01 - world.y / ${HEIGHT.toFixed(1)});
  float flicker = 0.9 + 0.1 * sin(uTime * (1.5 + seed.y * 2.0) + seed.y * 50.0);
  vLight = tint * lit * flicker * min(1.0, size / 5.0);
}`,
    fragmentShader: /* glsl */ `
varying vec3 vLight;
void main() {
  float d = length(gl_PointCoord * 2.0 - 1.0);
  if (d > 1.0) discard;
  float core = smoothstep(0.19, 0.08, d);
  float halo = pow(1.0 - d, 3.2);
  vec3 color = mix(vLight, vec3(dot(vLight, vec3(0.5))), core * 0.4) * core * 4.4 + vLight * halo * 0.44;
  gl_FragColor = vec4(color, 1.0);
  ${outputChunk}
}`,
  });
  const bulbs = new Points(geometry, material);
  bulbs.frustumCulled = false;
  bulbs.renderOrder = 20;
  bulbs.onBeforeRender = () => {
    material.uniforms.uScale.value = pointScale();
  };
  return bulbs;
}

const palettes: Record<LightMode, string[]> = {
  warm: ['#ff9e42', '#ff9e42', '#ff9e42'],
  color: ['#ff4f2e', '#ffb53a', '#4fbf74'],
  twinkle: ['#ffa84f', '#ffc887', '#ff8f33'],
};

export class Tree {
  readonly group = new Group();
  readonly anchors: TreeAnchors;
  mode: LightMode = 'warm';

  private readonly near: Mesh;
  private readonly far: Mesh;
  private readonly bulbs: Points;
  private readonly star: StarTopper;
  private readonly colors = new Map<string, Color>();
  private readonly center = new Vector3(0, 5, 0);
  private target = 0;
  private reveal = 0;

  constructor(gltf: GLTF, anchors: TreeAnchors, quality: Quality, pointScale: () => number, star?: BufferGeometry) {
    this.anchors = anchors;
    const mesh = (name: string): Mesh => {
      const found = gltf.scene.getObjectByName(name);
      if (!(found instanceof Mesh)) throw new Error(`tree.glb에 ${name} 노드가 없습니다`);
      return found;
    };
    this.near = mesh('tree-foliage');
    this.far = mesh('tree-foliage-lod1');
    const foliage = barkMaterial(this.near.material as MeshStandardMaterial, { cutout: true, bulbs: true, coverage: quality.antialias });
    this.near.material = foliage;
    this.far.material = foliage;
    const trunk = mesh('tree-trunk');
    trunk.material = barkMaterial(trunk.material as MeshStandardMaterial, { cutout: false, bulbs: true, coverage: false });
    const planter = mesh('tree-planter');
    planter.material = barkMaterial(planter.material as MeshStandardMaterial, { cutout: false, bulbs: false, coverage: false });
    if (!quality.detailedFoliage) this.near.removeFromParent();

    this.bulbs = createBulbs(anchors.lights, pointScale);
    this.star = new StarTopper(new Vector3(...anchors.topper), star);
    this.group.add(gltf.scene, this.bulbs, this.star.group);
  }

  get isLit(): boolean {
    return this.target === 1;
  }

  /** 점등이나 소등이 끝나서 밝기가 더 바뀌지 않으면 true */
  get settled(): boolean {
    return this.reveal === this.target;
  }

  /** 불을 켜면 아래에서 위로 차례로 밝아진다. */
  setLit(lit: boolean, instant = false): void {
    this.target = lit ? 1 : 0;
    if (instant) this.reveal = this.target;
  }

  update(dt: number, time: number, camera: Vector3): void {
    const step = dt / (this.target > this.reveal ? 2.6 : 0.7);
    this.reveal += Math.max(-step, Math.min(step, this.target - this.reveal));
    lighting.uReveal.value = this.reveal;
    this.bulbs.visible = this.reveal > 0.001;
    this.star.update(camera, this.reveal);

    const total = lighting.uTree.value.setRGB(0, 0, 0);
    lighting.uBulbs.value.forEach((color, i) => {
      const hex = palettes[this.mode][i];
      if (!this.colors.has(hex)) this.colors.set(hex, new Color(hex));
      const pulse = this.mode === 'twinkle' ? 0.55 + 0.45 * Math.sin(time * 2.2 + (i * Math.PI * 2) / 3) : 1;
      color.copy(this.colors.get(hex) as Color).multiplyScalar(pulse);
      total.add(color);
    });
    total.multiplyScalar((1 / 3) * this.reveal * this.reveal);

    if (this.near.parent) {
      const close = camera.distanceTo(this.center) < LOD_DISTANCE;
      this.near.visible = close;
      this.far.visible = !close;
    }
  }
}
