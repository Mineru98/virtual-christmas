import { BufferAttribute, BufferGeometry, Color, Points, ShaderMaterial, Vector3 } from 'three';
import { lighting, outputChunk } from './lighting';

/** 카메라를 따라다니는 상자 안에서 눈을 순환시킨다. 위치 계산은 모두 GPU에서 한다. */
export function createSnowfall(count: number, pointScale: () => number): Points {
  const positions = new Float32Array(count * 3);
  const seeds = new Float32Array(count * 4);
  for (let i = 0; i < count; i++) {
    positions[i * 3] = Math.random();
    positions[i * 3 + 1] = Math.random();
    positions[i * 3 + 2] = Math.random();
    seeds[i * 4] = 0.55 + Math.random() * 0.75;
    seeds[i * 4 + 1] = 0.016 + Math.pow(Math.random(), 3) * 0.03;
    seeds[i * 4 + 2] = Math.random() * Math.PI * 2;
    seeds[i * 4 + 3] = 0.08 + Math.random() * 0.35;
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(positions, 3));
  geometry.setAttribute('seed', new BufferAttribute(seeds, 4));

  const material = new ShaderMaterial({
    transparent: true,
    depthWrite: false,
    uniforms: {
      uTime: lighting.uTime,
      uTree: lighting.uTree,
      uScale: { value: 1 },
      uBox: { value: new Vector3(26, 15, 26) },
      uColor: { value: new Color('#d9d3e6').multiplyScalar(0.62) },
    },
    vertexShader: /* glsl */ `
attribute vec4 seed;
uniform float uTime, uScale;
uniform vec3 uBox, uTree;
varying vec4 vLight;
void main() {
  vec3 p = position * uBox;
  p.y -= uTime * seed.x;
  p.x += uTime * 0.22 + sin(uTime * 0.7 + seed.z) * seed.w;
  p.z += uTime * 0.09 + cos(uTime * 0.55 + seed.z * 1.7) * seed.w;
  vec3 center = cameraPosition + vec3(0.0, 1.5, 0.0);
  p = mod(p - center + uBox * 0.5, uBox) - uBox * 0.5 + center;
  vec4 view = viewMatrix * vec4(p, 1.0);
  float dist = max(-view.z, 0.01);
  gl_Position = projectionMatrix * view;
  gl_PointSize = clamp(seed.y * uScale / dist, 1.4, 40.0);
  float fade = smoothstep(0.5, 1.8, dist) * (1.0 - smoothstep(uBox.x * 0.36, uBox.x * 0.5, dist)) * step(0.02, p.y);
  float glow = 1.0 / (1.0 + dot(p.xz, p.xz) * 0.02);
  vLight = vec4(uTree * glow * 0.5, fade);
}`,
    fragmentShader: /* glsl */ `
uniform vec3 uColor;
varying vec4 vLight;
void main() {
  float d = length(gl_PointCoord * 2.0 - 1.0);
  float a = smoothstep(1.0, 0.25, d) * vLight.a;
  if (a < 0.01) discard;
  gl_FragColor = vec4(uColor + vLight.rgb, a * 0.85);
  ${outputChunk}
}`,
  });
  const snow = new Points(geometry, material);
  snow.frustumCulled = false;
  snow.renderOrder = 30;
  snow.onBeforeRender = () => {
    material.uniforms.uScale.value = pointScale();
  };
  return snow;
}
