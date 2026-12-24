import { AdditiveBlending, HalfFloatType, LinearFilter, ShaderMaterial, Vector2, WebGLRenderTarget, type Texture, type WebGLRenderer } from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';

const vertexShader = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}`;

const downShader = /* glsl */ `
uniform sampler2D uInput;
uniform vec2 uTexel;
uniform float uThreshold;
varying vec2 vUv;
vec3 pick(vec2 offset) {
  vec3 c = texture2D(uInput, vUv + offset * uTexel).rgb;
  float peak = max(c.r, max(c.g, c.b));
  return c * (max(peak - uThreshold, 0.0) / max(peak, 1e-4));
}
void main() {
  vec3 sum = pick(vec2(0.0)) * 4.0;
  sum += pick(vec2(-1.0)) + pick(vec2(1.0)) + pick(vec2(1.0, -1.0)) + pick(vec2(-1.0, 1.0));
  gl_FragColor = vec4(min(sum / 8.0, vec3(24.0)), 1.0);
}`;

const upShader = /* glsl */ `
uniform sampler2D uInput;
uniform vec2 uTexel;
varying vec2 vUv;
vec3 pick(vec2 offset) {
  return texture2D(uInput, vUv + offset * uTexel).rgb;
}
void main() {
  vec3 sum = pick(vec2(-2.0, 0.0)) + pick(vec2(2.0, 0.0)) + pick(vec2(0.0, -2.0)) + pick(vec2(0.0, 2.0));
  sum += (pick(vec2(-1.0, 1.0)) + pick(vec2(1.0, 1.0)) + pick(vec2(1.0, -1.0)) + pick(vec2(-1.0, -1.0))) * 2.0;
  gl_FragColor = vec4(sum / 12.0, 1.0);
}`;

const mixShader = /* glsl */ `
uniform sampler2D uInput;
uniform sampler2D uBloom;
uniform float uStrength;
uniform float uVignette;
varying vec2 vUv;
void main() {
  vec3 color = texture2D(uInput, vUv).rgb + texture2D(uBloom, vUv).rgb * uStrength;
  vec2 c = vUv - 0.5;
  color *= 1.0 - uVignette * smoothstep(0.18, 0.62, dot(c, c) * 1.6);
  gl_FragColor = vec4(color, 1.0);
}`;

/** WebGLRenderer.setEffects에 연결하는 블룸과 비네트 */
export class BloomEffect {
  readonly needsSwap = true;
  strength = 0.16;
  vignette = 0.42;

  private readonly mips: WebGLRenderTarget[] = [];
  private readonly quad = new FullScreenQuad();
  private readonly down = this.material(downShader, { uThreshold: { value: 0 } });
  private readonly up = this.material(upShader, {});
  private readonly mix = this.material(mixShader, { uBloom: { value: null }, uStrength: { value: 0 }, uVignette: { value: 0 } });

  constructor(levels = 5) {
    this.up.blending = AdditiveBlending;
    for (let i = 0; i < levels; i++) {
      this.mips.push(new WebGLRenderTarget(1, 1, { type: HalfFloatType, minFilter: LinearFilter, magFilter: LinearFilter, depthBuffer: false }));
    }
  }

  private material(fragmentShader: string, uniforms: ShaderMaterial['uniforms']): ShaderMaterial {
    return new ShaderMaterial({
      vertexShader,
      fragmentShader,
      uniforms: { uInput: { value: null }, uTexel: { value: new Vector2() }, ...uniforms },
      depthTest: false,
      depthWrite: false,
      toneMapped: false,
    });
  }

  setSize(width: number, height: number): void {
    this.mips.forEach((mip, i) => mip.setSize(Math.max(1, width >> (i + 1)), Math.max(1, height >> (i + 1))));
  }

  private pass(renderer: WebGLRenderer, material: ShaderMaterial, input: Texture, size: { width: number; height: number }, output: WebGLRenderTarget): void {
    material.uniforms.uInput.value = input;
    material.uniforms.uTexel.value.set(0.5 / size.width, 0.5 / size.height);
    this.quad.material = material;
    renderer.setRenderTarget(output);
    this.quad.render(renderer);
  }

  render(renderer: WebGLRenderer, writeBuffer: WebGLRenderTarget, readBuffer: WebGLRenderTarget): void {
    const autoClear = renderer.autoClear;
    renderer.autoClear = false;
    let input: WebGLRenderTarget = readBuffer;
    this.mips.forEach((mip, i) => {
      this.down.uniforms.uThreshold.value = i === 0 ? 0.9 : 0;
      this.pass(renderer, this.down, input.texture, mip, mip);
      input = mip;
    });
    for (let i = this.mips.length - 1; i > 0; i--) {
      this.pass(renderer, this.up, this.mips[i].texture, this.mips[i], this.mips[i - 1]);
    }
    this.mix.uniforms.uBloom.value = this.mips[0].texture;
    this.mix.uniforms.uStrength.value = this.strength;
    this.mix.uniforms.uVignette.value = this.vignette;
    this.pass(renderer, this.mix, readBuffer.texture, readBuffer, writeBuffer);
    renderer.autoClear = autoClear;
  }
}
