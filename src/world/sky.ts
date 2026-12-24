import {
  AdditiveBlending,
  BackSide,
  BufferAttribute,
  BufferGeometry,
  Color,
  Group,
  IcosahedronGeometry,
  Mesh,
  PlaneGeometry,
  Points,
  ShaderMaterial,
  Vector3,
} from 'three';
import { lighting, outputChunk } from './lighting';

const STAR_COUNT = 620;
const RADIUS = 380;

/** 노을이 남은 이른 밤하늘. 노을은 트리 뒤쪽(북쪽) 지평선에 둔다. */
export function createSky(pointScale: () => number): Group {
  const group = new Group();

  const dome = new Mesh(
    new IcosahedronGeometry(RADIUS, 4),
    new ShaderMaterial({
      side: BackSide,
      depthWrite: false,
      uniforms: {
        uZenith: { value: new Color('#141a35') },
        uMiddle: { value: new Color('#3b3258') },
        uHorizon: { value: new Color('#8a5a5c') },
        uGlow: { value: new Color('#ff9a4d') },
        uGlowDir: { value: new Vector3(0.22, 0, -1).normalize() },
      },
      vertexShader: /* glsl */ `
varying vec3 vDir;
void main() {
  vDir = position;
  vec4 clip = projectionMatrix * mat4(mat3(viewMatrix)) * vec4(position, 1.0);
  gl_Position = clip.xyww;
}`,
      fragmentShader: /* glsl */ `
uniform vec3 uZenith, uMiddle, uHorizon, uGlow, uGlowDir;
varying vec3 vDir;
float grain(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
void main() {
  vec3 d = normalize(vDir);
  float h = max(d.y, 0.0);
  float side = max(dot(normalize(vec3(d.x, 0.0, d.z)), uGlowDir), 0.0);
  vec3 horizon = mix(uHorizon * 0.55, uHorizon, side);
  vec3 color = mix(horizon, uMiddle, smoothstep(0.0, 0.2, h));
  color = mix(color, uZenith, smoothstep(0.1, 0.62, h));
  color += uGlow * pow(side, 2.4) * exp(-h * 9.0) * 0.55;
  color += (grain(gl_FragCoord.xy) - 0.5) / 180.0;
  gl_FragColor = vec4(max(color, 0.0), 1.0);
  ${outputChunk}
}`,
    }),
  );
  dome.renderOrder = 5;
  dome.frustumCulled = false;
  group.add(dome);

  group.add(createStars(pointScale), createMoon());
  return group;
}

function createStars(pointScale: () => number): Points {
  const positions = new Float32Array(STAR_COUNT * 3);
  const seeds = new Float32Array(STAR_COUNT * 2);
  const v = new Vector3();
  for (let i = 0; i < STAR_COUNT; i++) {
    const y = 0.16 + 0.84 * Math.random();
    const a = Math.random() * Math.PI * 2;
    const r = Math.sqrt(1 - y * y);
    v.set(Math.cos(a) * r, y, Math.sin(a) * r).multiplyScalar(RADIUS * 0.98);
    v.toArray(positions, i * 3);
    seeds[i * 2] = Math.random();
    seeds[i * 2 + 1] = 0.35 + Math.pow(Math.random(), 5) * 2.4;
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(positions, 3));
  geometry.setAttribute('seed', new BufferAttribute(seeds, 2));
  const material = new ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: AdditiveBlending,
    uniforms: { uTime: lighting.uTime, uScale: { value: 1 } },
    vertexShader: /* glsl */ `
attribute vec2 seed;
uniform float uTime, uScale;
varying float vLight;
void main() {
  vec4 clip = projectionMatrix * mat4(mat3(viewMatrix)) * vec4(position, 1.0);
  gl_Position = clip.xyww;
  float size = seed.y * uScale * 0.0024;
  gl_PointSize = max(size, 1.6);
  float twinkle = 0.75 + 0.25 * sin(uTime * (1.0 + seed.x * 2.0) + seed.x * 40.0);
  vLight = twinkle * min(seed.y, 1.4) * smoothstep(0.16, 0.5, position.y / 380.0);
}`,
    fragmentShader: /* glsl */ `
varying float vLight;
void main() {
  float d = length(gl_PointCoord * 2.0 - 1.0);
  float a = smoothstep(1.0, 0.1, d);
  gl_FragColor = vec4(vec3(1.0, 0.93, 0.86) * a * vLight * 0.8, 1.0);
  ${outputChunk}
}`,
  });
  const stars = new Points(geometry, material);
  stars.frustumCulled = false;
  stars.renderOrder = 6;
  stars.onBeforeRender = () => {
    material.uniforms.uScale.value = pointScale();
  };
  return stars;
}

function createMoon(): Mesh {
  const moon = new Mesh(
    new PlaneGeometry(90, 90),
    new ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: AdditiveBlending,
      vertexShader: /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv * 2.0 - 1.0;
  gl_Position = (projectionMatrix * modelViewMatrix * vec4(position, 1.0)).xyww;
}`,
      fragmentShader: /* glsl */ `
varying vec2 vUv;
void main() {
  float d = length(vUv);
  float disc = smoothstep(0.155, 0.145, d);
  float shade = 0.86 + 0.14 * sin(vUv.x * 34.0) * sin(vUv.y * 27.0 + 1.3);
  float halo = pow(max(1.0 - d, 0.0), 4.0) * 0.32;
  gl_FragColor = vec4(vec3(1.0, 0.93, 0.8) * (disc * shade * 1.5 + halo), 1.0);
  ${outputChunk}
}`,
    }),
  );
  moon.position.copy(lighting.uMoonDir.value).multiplyScalar(RADIUS * 0.9);
  moon.lookAt(0, 0, 0);
  moon.renderOrder = 7;
  moon.onBeforeRender = (_renderer, _scene, camera) => {
    moon.position.copy(lighting.uMoonDir.value).multiplyScalar(300).add(camera.position);
  };
  return moon;
}
