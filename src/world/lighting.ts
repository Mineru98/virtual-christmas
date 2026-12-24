import { Color, Vector3 } from 'three';

const linear = (hex: string, intensity: number) => new Color(hex).multiplyScalar(intensity);

/** 모든 재질이 함께 쓰는 조명 값. 같은 객체를 uniform으로 공유하므로 한 번만 바꾸면 된다. */
export const lighting = {
  uTime: { value: 0 },
  uSky: { value: linear('#7a6d9e', 0.42) },
  uMoon: { value: linear('#a9a4d8', 0.16) },
  uMoonDir: { value: new Vector3(-0.45, 0.62, 0.64).normalize() },
  uLamp: { value: linear('#ffa347', 1.9) },
  uFire: { value: linear('#ff7a2a', 2.4) },
  uFirePos: { value: new Vector3(-16, 0.5, 9) },
  /** 트리 전구 묶음 3개의 색과 세기 */
  uBulbs: { value: [linear('#ffb45c', 1), linear('#ffb45c', 1), linear('#ffb45c', 1)] },
  /** 트리 전체가 주변을 비추는 빛 */
  uTree: { value: linear('#ffb45c', 1) },
  /** 전구가 켜진 높이의 비율 */
  uReveal: { value: 1 },
  uFog: { value: new Color('#7a5058') },
  uFogDensity: { value: 0.0125 },
};

export const fogChunk = /* glsl */ `
uniform vec3 uFog;
uniform float uFogDensity;
vec3 applyFog(vec3 color, float dist) {
  float f = 1.0 - exp(-pow(dist * uFogDensity, 1.35));
  return mix(color, uFog, f);
}`;

export const outputChunk = /* glsl */ `
#include <tonemapping_fragment>
#include <colorspace_fragment>`;
