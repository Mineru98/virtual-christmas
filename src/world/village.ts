import {
  AdditiveBlending,
  BufferAttribute,
  BufferGeometry,
  Color,
  DoubleSide,
  Group,
  InstancedMesh,
  Matrix4,
  Mesh,
  MeshStandardMaterial,
  Points,
  Quaternion,
  ShaderMaterial,
  Vector3,
  type Object3D,
  type Texture,
} from 'three';
import type { GLTF } from 'three/addons/loaders/GLTFLoader.js';
import type { Assets } from '../core/assets';
import { Ice } from './ice';
import { fogChunk, lighting, outputChunk } from './lighting';
import { surfaceMaterial, type LightMask } from './surface';
import { HeightField, Terrain, type Collider } from './terrain';

type MaskScale = LightMask['scale'];

interface VillageData {
  light: Record<'terrain' | 'buildings', MaskScale>;
  colliders: Collider[];
  forest: { variant: 'a' | 'b'; p: [number, number, number]; ry: number; s: number }[];
}

export interface Village {
  group: Group;
  terrain: Terrain;
  /** 종, 스위치처럼 따로 움직이는 부품 */
  parts: Map<string, Object3D>;
  /** spot-으로 시작하는 빈 노드의 위치. 이름에서 spot-은 뺀다. */
  spots: Map<string, Vector3>;
  chimneys: Vector3[];
  lamps: Vector3[];
  fire: Vector3;
  ice: Ice;
}

const movingParts = new Set(['bell', 'bell-rope', 'switch-left', 'switch-right']);

/** 불을 켰을 때 광장이 눈에 띄게 밝아지도록 트리의 빛만 키우는 배율 */
const TREE_GAIN = 1.5;

const plainVertex = /* glsl */ `
varying vec2 vUv;
varying vec3 vWorld, vNormal;
#ifdef HAS_COLOR
attribute vec4 color;
varying vec4 vColor;
#endif
void main() {
#ifdef HAS_COLOR
  vColor = color;
#endif
  vUv = uv;
  mat4 model = modelMatrix;
#ifdef USE_INSTANCING
  model = modelMatrix * instanceMatrix;
#endif
  vec4 world = model * vec4(position, 1.0);
  vWorld = world.xyz;
  vNormal = normalize(mat3(model) * normal);
  gl_Position = projectionMatrix * viewMatrix * world;
}`;

/** 창문, 가로등, 처마 전구처럼 스스로 빛나는 면 */
function emissiveMaterial(source: MeshStandardMaterial, gain: number): ShaderMaterial {
  const map: Texture | null = source.emissiveMap ?? source.map;
  return new ShaderMaterial({
    defines: map ? { HAS_MAP: '' } : {},
    uniforms: { ...lighting, uMap: { value: map }, uTint: { value: source.emissive.clone().multiplyScalar(gain) } },
    vertexShader: plainVertex,
    fragmentShader: /* glsl */ `
uniform sampler2D uMap;
uniform vec3 uTint;
varying vec2 vUv;
varying vec3 vWorld;
${fogChunk}
void main() {
  vec3 color = uTint;
#ifdef HAS_MAP
  color *= texture2D(uMap, vUv).rgb;
#endif
  gl_FragColor = vec4(applyFog(color, length(cameraPosition - vWorld) * 0.7), 1.0);
  ${outputChunk}
}`,
  });
}

/** 멀리 보이는 숲. 하늘빛과 광장에서 번지는 등불만 계산한다. */
function forestMaterial(source: MeshStandardMaterial, vertexColors: boolean): ShaderMaterial {
  const cutout = source.alphaTest > 0;
  return new ShaderMaterial({
    side: cutout ? DoubleSide : source.side,
    defines: { ...(cutout ? { CUTOUT: '' } : {}), ...(vertexColors ? { HAS_COLOR: '' } : {}) },
    uniforms: { ...lighting, uMap: { value: source.map } },
    vertexShader: plainVertex,
    fragmentShader: /* glsl */ `
uniform sampler2D uMap;
uniform vec3 uSky, uMoonDir, uLamp;
varying vec2 vUv;
varying vec3 vWorld, vNormal;
#ifdef HAS_COLOR
varying vec4 vColor;
#endif
${fogChunk}
void main() {
  vec4 tex = texture2D(uMap, vUv);
#ifdef CUTOUT
  if (tex.a < 0.5) discard;
#endif
  float open = 1.0;
#ifdef HAS_COLOR
  open = vColor.r;
#endif
  vec3 N = normalize(vNormal);
  if (!gl_FrontFacing) N = -N;
  vec3 inward = normalize(vec3(-vWorld.x, 2.0, -vWorld.z));
  float reach = smoothstep(52.0, 28.0, length(vWorld.xz)) * smoothstep(9.0, 0.0, vWorld.y);
  vec3 light = uSky * (0.35 + 0.65 * open) * (0.75 + 0.25 * N.y) + uSky * 0.35 * max(dot(N, uMoonDir), 0.0);
  light += uLamp * 0.13 * reach * (0.5 + 0.5 * dot(N, inward)) * open;
  gl_FragColor = vec4(applyFog(tex.rgb * light, length(cameraPosition - vWorld)), 1.0);
  ${outputChunk}
}`,
  });
}

/** 멀리 보이는 산. 정점 색에 눈과 바위의 비율이 들어 있다. */
function mountainMaterial(): ShaderMaterial {
  return new ShaderMaterial({
    defines: { HAS_COLOR: '' },
    uniforms: { ...lighting, uShade: { value: new Color('#4a4468') } },
    vertexShader: plainVertex,
    fragmentShader: /* glsl */ `
uniform vec3 uShade, uMoonDir, uFog;
varying vec3 vWorld, vNormal;
varying vec4 vColor;
void main() {
  vec3 N = normalize(vNormal);
  float light = 0.34 + 0.95 * pow(max(dot(N, normalize(uMoonDir * vec3(1.0, 0.45, 1.0))), 0.0), 1.4);
  vec3 color = uShade * vColor.rgb * light;
  float haze = 0.16 + 0.74 * (1.0 - smoothstep(-4.0, 30.0, vWorld.y));
  gl_FragColor = vec4(mix(color, uFog, haze), 1.0);
  ${outputChunk}
}`,
  });
}

/** 가로등 둘레에 번지는 빛 */
function createLampGlow(lamps: Vector3[], pointScale: () => number): Points {
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(new Float32Array(lamps.flatMap((p) => p.toArray())), 3));
  const material = new ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: AdditiveBlending,
    uniforms: { uLamp: lighting.uLamp, uScale: { value: 1 } },
    vertexShader: /* glsl */ `
uniform float uScale;
varying float vFade;
void main() {
  vec4 view = viewMatrix * vec4(position + normalize(cameraPosition - position) * 0.25, 1.0);
  gl_Position = projectionMatrix * view;
  gl_PointSize = min(2.5 * uScale / max(-view.z, 0.1), 420.0);
  vFade = smoothstep(0.6, 2.4, -view.z) * exp(view.z * 0.012);
}`,
    fragmentShader: /* glsl */ `
uniform vec3 uLamp;
varying float vFade;
void main() {
  float d = length(gl_PointCoord * 2.0 - 1.0);
  gl_FragColor = vec4(uLamp * pow(max(1.0 - d, 0.0), 2.6) * 0.3 * vFade, 1.0);
  ${outputChunk}
}`,
  });
  const glow = new Points(geometry, material);
  glow.frustumCulled = false;
  glow.renderOrder = 21;
  glow.onBeforeRender = () => {
    material.uniforms.uScale.value = pointScale();
  };
  return glow;
}

function plantForest(model: GLTF, trees: VillageData['forest']): Group {
  const forest = new Group();
  const matrix = new Matrix4();
  const turn = new Quaternion();
  const up = new Vector3(0, 1, 0);
  for (const variant of ['a', 'b'] as const) {
    const spots = trees.filter((tree) => tree.variant === variant);
    const source = model.scene.getObjectByName(`forest-tree-${variant}`);
    source?.updateWorldMatrix(true, true);
    source?.traverse((node) => {
      if (!(node instanceof Mesh)) return;
      const mesh = new InstancedMesh(node.geometry, forestMaterial(node.material as MeshStandardMaterial, node.geometry.hasAttribute('color')), spots.length);
      spots.forEach(({ p, ry, s }, i) => {
        matrix.compose(new Vector3(...p), turn.setFromAxisAngle(up, ry), new Vector3(s, s, s)).multiply(node.matrixWorld);
        mesh.setMatrixAt(i, matrix);
      });
      mesh.computeBoundingSphere();
      forest.add(mesh);
    });
  }
  return forest;
}

/** 마을 모델을 불러와서 재질을 바꾸고, 충돌과 행동 위치를 정리한다. */
export async function loadVillage(assets: Assets, pointScale: () => number): Promise<Village> {
  const [model, forest, data, terrainLight, buildingLight] = await Promise.all([
    assets.model('village.glb'),
    assets.model('forest.glb'),
    assets.json<VillageData>('village.json'),
    assets.texture('terrain-light.ktx2'),
    assets.texture('buildings-light.ktx2'),
  ]);
  const mask = (texture: Texture, [sky, lamp, tree, fire]: MaskScale): LightMask => ({ texture, scale: [sky, lamp, tree * TREE_GAIN, fire] });
  const masks = { terrain: mask(terrainLight, data.light.terrain), buildings: mask(buildingLight, data.light.buildings) };
  const find = (name: string): Object3D => {
    const node = model.scene.getObjectByName(name);
    if (!node) throw new Error(`village.glb에 ${name} 노드가 없습니다`);
    return node;
  };
  const at = (node: Object3D) => node.getWorldPosition(new Vector3());
  const parts: Village['parts'] = new Map();
  const spots: Village['spots'] = new Map();
  const chimneys: Vector3[] = [];
  const lamps: Vector3[] = [];
  const height = new HeightField();
  model.scene.updateMatrixWorld(true);
  model.scene.traverse((node) => {
    const { name } = node;
    if (name.startsWith('spot-')) spots.set(name.slice(5), at(node));
    else if (name.startsWith('fx-chimney')) chimneys.push(at(node));
    else if (name.startsWith('fx-lamp')) lamps.push(at(node));
    if (movingParts.has(name)) parts.set(name, node);
    if (!(node instanceof Mesh)) return;

    const source = node.material as MeshStandardMaterial;
    const vertexColors = node.geometry.hasAttribute('color');
    const group = /^static-(terrain|buildings)-/.exec(name)?.[1] as 'terrain' | 'buildings' | undefined;
    if (group) {
      const snowEdge = name === 'static-terrain-cobble' ? source.aoMap : null;
      node.material = surfaceMaterial(source, masks[group], { snow: /snow/.test(name), snowEdge, vertexColors });
      if (group === 'terrain') height.rasterize(node.geometry, node.matrixWorld);
    } else if (name === 'rink-ice') {
      height.rasterize(node.geometry, node.matrixWorld);
    } else if (name.startsWith('emissive-')) {
      node.material = emissiveMaterial(source, name === 'emissive-windows' ? 1.7 : 3.4);
    } else if (name === 'backdrop-mountains') {
      node.material = mountainMaterial();
      node.frustumCulled = false;
    }
  });

  // 산책 범위 바로 바깥의 나무. 캐릭터와 카메라가 잎 속으로 들어가지 않게 한다.
  const trees: Collider[] = data.forest.filter(({ p: [x, , z] }) => Math.hypot(x, z) < 40).map(({ p: [x, , z], s }) => ({ type: 'circle', x, z, r: 1.6 * s }));
  const group = new Group();
  group.add(model.scene, plantForest(forest, data.forest), createLampGlow(lamps, pointScale));
  return {
    group,
    terrain: new Terrain([...data.colliders, ...trees], height),
    parts,
    spots,
    chimneys,
    lamps,
    fire: at(find('fx-fire')),
    ice: new Ice(find('rink-ice') as Mesh, masks.terrain),
  };
}
