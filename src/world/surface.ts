import { ShaderMaterial, Vector4, type Material, type MeshStandardMaterial, type Texture } from 'three';
import { fogChunk, lighting, outputChunk } from './lighting';

/** 조명 네 종류를 채널로 나눈 라이트맵. scale은 저장할 때 나눈 값이다. */
export interface LightMask {
  texture: Texture;
  /** [하늘, 등불, 트리, 모닥불] */
  scale: [number, number, number, number];
}

export interface SurfaceOptions {
  /** 눈이면 반짝임을 더한다. */
  snow?: boolean;
  /** 눈이 끝나는 선까지의 거리. 광장 가운데에서 가로세로 32 m를 담으며, 흰색이 0.6 m이다. */
  snowEdge?: Texture | null;
  vertexColors?: boolean;
}

const vertexShader = /* glsl */ `
attribute vec2 uv1;
#ifdef HAS_COLOR
attribute vec4 color;
varying vec4 vColor;
#endif
varying vec2 vUv, vMask;
varying vec3 vNormal, vWorld;
void main() {
#ifdef HAS_COLOR
  vColor = color;
#endif
  vUv = uv;
  vMask = uv1;
  vec4 world = modelMatrix * vec4(position, 1.0);
  vWorld = world.xyz;
  vNormal = normalize(mat3(modelMatrix) * normal);
  gl_Position = projectionMatrix * viewMatrix * world;
}`;

const fragmentShader = /* glsl */ `
uniform sampler2D uMap, uNormalMap, uOrm, uMask, uSnowEdge;
uniform vec4 uMaskScale;
uniform vec3 uSky, uMoonDir, uLamp, uTree, uFire, uFirePos;
#ifdef HAS_COLOR
varying vec4 vColor;
#endif
varying vec2 vUv, vMask;
varying vec3 vNormal, vWorld;
${fogChunk}

vec3 detailNormal(vec3 N, vec3 sampled) {
  vec3 dp1 = dFdx(vWorld), dp2 = dFdy(vWorld);
  vec2 duv1 = dFdx(vUv), duv2 = dFdy(vUv);
  vec3 p2 = cross(dp2, N), p1 = cross(N, dp1);
  vec3 T = p2 * duv1.x + p1 * duv2.x;
  vec3 B = p2 * duv1.y + p1 * duv2.y;
  float s = inversesqrt(max(max(dot(T, T), dot(B, B)), 1e-12));
  vec3 n = sampled * 2.0 - 1.0;
  return normalize(T * s * n.x + B * s * n.y + N * n.z);
}

// 라이트맵에는 면 전체의 밝기만 있으므로, 빛이 오는 방향과 요철의 각도로 밝기를 보정한다.
float relief(vec3 N, vec3 G, vec3 L) {
  return clamp((dot(N, L) + 0.35) / (max(dot(G, L), 0.0) + 0.35), 0.35, 1.7);
}

float glint(vec3 R, vec3 L, float power) {
  return pow(max(dot(R, L), 0.0), power);
}

vec3 hash(vec2 p) {
  return fract(sin(vec3(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)), dot(p, vec2(419.2, 371.9)))) * 43758.5453);
}

float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i).x, hash(i + vec2(1, 0)).x, f.x), mix(hash(i + vec2(0, 1)).x, hash(i + vec2(1, 1)).x, f.x), f.y);
}

void main() {
  vec4 tex = texture2D(uMap, vUv);
  vec3 albedo = tex.rgb;
#ifdef HAS_COLOR
  albedo *= vColor.rgb;
#endif
  vec3 orm = texture2D(uOrm, vUv).rgb;
  vec3 G = normalize(vNormal);
  vec3 N = detailNormal(G, texture2D(uNormalMap, vUv).xyz);
#ifdef SNOW_EDGE
  // 눈이 끝나는 곳에서는 눈이 돌 위에 얇고 불규칙하게 남는다.
  float gap = texture2D(uSnowEdge, vWorld.xz / 32.0 + 0.5).r * 0.6;
  float ragged = noise(vWorld.xz * 4.0) * 0.6 + noise(vWorld.xz * 15.0) * 0.4;
  float cover = smoothstep(0.07, -0.05, gap - 0.07 - ragged * 0.4);
  albedo = mix(albedo, vec3(0.516, 0.514, 0.527), cover);
  orm.rg = mix(orm.rg, vec2(1.0, 0.9), cover);
  N = normalize(mix(N, G, cover * 0.8));
#endif

  vec4 mask = texture2D(uMask, vMask);
  mask = mask * mask * uMaskScale;

  vec3 toTree = normalize(vec3(0.0, 4.5, 0.0) - vWorld);
  vec3 toFire = normalize(uFirePos - vWorld);
  vec3 V = normalize(cameraPosition - vWorld);
  vec3 R = reflect(-V, N);

  vec3 sky = uSky * mask.r * relief(N, G, uMoonDir);
  vec3 lamp = uLamp * mask.g * (0.72 + 0.28 * dot(N, G) + 0.5 * (dot(N, V) - dot(G, V)));
  vec3 tree = uTree * mask.b * relief(N, G, toTree);
  vec3 fire = uFire * mask.a * relief(N, G, toFire);
  vec3 color = albedo * (sky + lamp + tree + fire) * mix(1.0, orm.r, 0.75);

  float gloss = 1.0 - orm.g;
  float power = mix(6.0, 90.0, gloss * gloss);
  float strength = 0.04 + 0.5 * gloss * gloss;
  color += strength * (sky * glint(R, uMoonDir, power) + tree * glint(R, toTree, power) + fire * glint(R, toFire, power));

#ifdef SNOW
  // 카메라가 움직일 때 눈 결정이 하나씩 반짝인다.
  vec2 grid = vWorld.xz * 38.0;
  vec3 h = hash(floor(grid));
  vec3 flake = normalize(vec3(h.x * 2.0 - 1.0, 1.1, h.y * 2.0 - 1.0));
  float pixel = max(length(dFdx(grid)), length(dFdy(grid)));
  float grain = smoothstep(max(0.17, pixel * 0.8), 0.0, length(fract(grid) - 0.3 - h.xy * 0.4));
  float spark = pow(max(dot(reflect(-V, flake), normalize(vec3(0.0, 6.0, 0.0) - vWorld)), 0.0), 70.0) * step(0.7, h.z);
  color += (lamp + tree + fire + sky * 0.6) * spark * grain * 14.0 * smoothstep(1.1, 0.3, pixel);
#endif

  color = applyFog(color, length(cameraPosition - vWorld));
  gl_FragColor = vec4(color, 1.0);
  ${outputChunk}
}`;

/** 라이트맵으로 빛을 계산하는 재질. 실시간 광원을 쓰지 않으므로 휴대폰에서도 가볍다. */
export function surfaceMaterial(source: Material, mask: LightMask, options: SurfaceOptions = {}): ShaderMaterial {
  const { map, normalMap, roughnessMap } = source as MeshStandardMaterial;
  return new ShaderMaterial({
    name: source.name,
    side: source.side,
    defines: {
      ...(options.vertexColors ? { HAS_COLOR: '' } : {}),
      ...(options.snow ? { SNOW: '' } : {}),
      ...(options.snowEdge ? { SNOW_EDGE: '' } : {}),
    },
    uniforms: {
      ...lighting,
      uMap: { value: map },
      uNormalMap: { value: normalMap },
      uOrm: { value: roughnessMap },
      uSnowEdge: { value: options.snowEdge ?? null },
      uMask: { value: mask.texture },
      uMaskScale: { value: new Vector4(...mask.scale) },
    },
    vertexShader,
    fragmentShader,
  });
}
