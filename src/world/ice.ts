import { CubeCamera, HalfFloatType, LinearMipmapLinearFilter, ShaderMaterial, Vector3, Vector4, WebGLCubeRenderTarget, type Mesh, type MeshStandardMaterial } from 'three';
import { MOVING_LAYER, type Engine } from '../core/engine';
import { fogChunk, lighting, outputChunk } from './lighting';
import type { LightMask } from './surface';

/** 빙판 한가운데에서 건물과 트리까지의 거리(m) */
const REACH = 23;

/**
 * 주변 풍경이 비치는 빙판.
 * 한가운데에서 찍어 둔 풍경을 쓰고, 보는 위치에 맞게 방향을 고친다. 매 프레임 장면을 다시 그리지 않아도 된다.
 */
export class Ice {
  private readonly camera: CubeCamera;

  constructor(mesh: Mesh, mask: LightMask) {
    const source = mesh.material as MeshStandardMaterial;
    const target = new WebGLCubeRenderTarget(256, { type: HalfFloatType, generateMipmaps: true, minFilter: LinearMipmapLinearFilter });
    this.camera = new CubeCamera(0.2, 420, target);
    mesh.geometry.computeBoundingBox();
    mesh.geometry.boundingBox?.getCenter(this.camera.position).applyMatrix4(mesh.matrixWorld);
    this.camera.position.y += 0.5;
    mesh.layers.set(MOVING_LAYER);
    mesh.material = new ShaderMaterial({
      name: 'ice',
      uniforms: {
        ...lighting,
        uMap: { value: source.map },
        uNormalMap: { value: source.normalMap },
        uOrm: { value: source.roughnessMap },
        uMask: { value: mask.texture },
        uMaskScale: { value: new Vector4(...mask.scale) },
        uScene: { value: target.texture },
        uCenter: { value: new Vector3().copy(this.camera.position) },
      },
      vertexShader: /* glsl */ `
attribute vec2 uv1;
varying vec2 vUv, vMask;
varying vec3 vWorld;
void main() {
  vUv = uv;
  vMask = uv1;
  vec4 world = modelMatrix * vec4(position, 1.0);
  vWorld = world.xyz;
  gl_Position = projectionMatrix * viewMatrix * world;
}`,
      fragmentShader: /* glsl */ `
uniform sampler2D uMap, uNormalMap, uOrm, uMask;
uniform samplerCube uScene;
uniform vec4 uMaskScale;
uniform vec3 uSky, uLamp, uTree, uFire, uCenter;
varying vec2 vUv, vMask;
varying vec3 vWorld;
${fogChunk}

vec3 sceneAt(vec3 N, vec3 V, float blur) {
  vec3 R = reflect(-V, N);
  R.y = max(R.y, 0.015);
  // 반지름이 REACH인 구와 만나는 점을 구해서 촬영한 위치와의 차이를 보정한다.
  vec3 from = vWorld - uCenter;
  float b = dot(from, R);
  float t = -b + sqrt(max(b * b - dot(from, from) + ${(REACH * REACH).toFixed(1)}, 0.0));
  return textureLod(uScene, from + R * t, blur).rgb;
}

void main() {
  vec3 albedo = texture2D(uMap, vUv).rgb;
  float rough = texture2D(uOrm, vUv).g;
  vec2 bump = (texture2D(uNormalMap, vUv).xy * 2.0 - 1.0) * 0.045;
  vec3 V = normalize(cameraPosition - vWorld);
  vec2 along = normalize(V.xz + 1e-4);

  // 얼음 표면이 거칠어서 비친 빛이 보는 방향으로 길게 늘어진다.
  float blur = 1.2 + rough * 3.2;
  vec3 reflection = vec3(0.0);
  for (int i = 0; i < 4; i++) {
    float tilt = (float(i) - 1.5) * (0.012 + rough * 0.045);
    reflection += sceneAt(normalize(vec3(bump.x + along.x * tilt, 1.0, bump.y + along.y * tilt)), V, blur);
  }
  reflection *= 0.25;

  vec4 mask = texture2D(uMask, vMask);
  mask = mask * mask * uMaskScale;
  vec3 light = uSky * mask.r + uLamp * mask.g + uTree * mask.b + uFire * mask.a;
  float fresnel = 0.06 + 0.94 * pow(1.0 - max(V.y, 0.0), 4.0);
  float shine = fresnel * (1.0 - rough * 0.55);
  vec3 color = albedo * light * (1.0 - shine) + reflection * shine;
  gl_FragColor = vec4(applyFog(color, length(cameraPosition - vWorld)), 1.0);
  ${outputChunk}
}`,
    });
  }

  /** 트리의 불빛이 바뀌면 비친 풍경도 다시 찍는다. */
  refresh(engine: Engine): void {
    engine.snapshot(this.camera);
  }
}
