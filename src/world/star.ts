import { AdditiveBlending, BufferGeometry, Float32BufferAttribute, Group, Mesh, MeshStandardMaterial, PlaneGeometry, ShaderMaterial, Vector3 } from 'three';
import { lighting, outputChunk } from './lighting';

const OUTER = 0.48;
const INNER = 0.2;
const DEPTH = 0.13;

/** 가운데가 볼록한 다섯 꼭짓점 별. 3D Builds에서 만든 별이 없을 때 쓴다. */
function facetedStar(): BufferGeometry {
  const rim = Array.from({ length: 10 }, (_, i) => {
    const radius = i % 2 ? INNER : OUTER;
    const angle = (i / 10) * Math.PI * 2;
    return [Math.sin(angle) * radius, Math.cos(angle) * radius, 0];
  });
  const positions: number[] = [];
  rim.forEach((point, i) => {
    const next = rim[(i + 1) % rim.length];
    positions.push(...next, ...point, 0, 0, DEPTH, ...point, ...next, 0, 0, -DEPTH);
  });
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new Float32BufferAttribute(positions, 3));
  geometry.computeVertexNormals();
  return geometry;
}

/** 트리 꼭대기의 별. 전구가 끝까지 켜지면 마지막으로 밝아진다. */
export class StarTopper {
  readonly group = new Group();
  private readonly star: Mesh<BufferGeometry, MeshStandardMaterial>;
  private readonly glow: Mesh<PlaneGeometry, ShaderMaterial>;

  constructor(at: Vector3, geometry: BufferGeometry = facetedStar()) {
    this.star = new Mesh(geometry, new MeshStandardMaterial({ color: '#e9b14c', metalness: 0.82, roughness: 0.24, emissive: '#ff9430', emissiveIntensity: 0 }));
    this.glow = new Mesh(
      new PlaneGeometry(5.6, 5.6),
      new ShaderMaterial({
        transparent: true,
        depthWrite: false,
        blending: AdditiveBlending,
        uniforms: { uTime: lighting.uTime, uPower: { value: 0 } },
        vertexShader: /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv * 2.0 - 1.0;
  vec4 view = modelViewMatrix * vec4(0.0, 0.0, 0.0, 1.0);
  // 별의 앞면을 덮지 않도록 뒤로 물린다.
  view.xyz += vec3(position.xy, -0.6);
  gl_Position = projectionMatrix * view;
}`,
        fragmentShader: /* glsl */ `
uniform float uTime, uPower;
varying vec2 vUv;
void main() {
  float d = length(vUv);
  float angle = atan(vUv.y, vUv.x);
  float rays = pow(abs(cos(angle * 2.5 + 0.785)), 14.0) * 0.5 + pow(abs(cos(angle * 4.0 + uTime * 0.05)), 30.0) * 0.3;
  float light = pow(max(1.0 - d, 0.0), 4.0) * 0.8 + rays * pow(max(1.0 - d, 0.0), 2.4) * 0.38;
  light *= 0.94 + 0.06 * sin(uTime * 2.1);
  gl_FragColor = vec4(vec3(1.0, 0.62, 0.26) * light * uPower, 1.0);
  ${outputChunk}
}`,
      }),
    );
    this.glow.renderOrder = 21;
    this.group.position.copy(at).add(new Vector3(0, 0.2, 0));
    this.group.add(this.star, this.glow);
  }

  /** 얇은 옆면이 보이지 않도록 카메라 쪽으로 천천히 돌린다. */
  update(camera: Vector3, reveal: number): void {
    const power = Math.max(0, Math.min(1, (reveal - 0.95) / 0.05));
    this.star.material.emissiveIntensity = power * 0.6;
    this.glow.material.uniforms.uPower.value = power;
    this.glow.visible = power > 0;
    this.star.rotation.y = Math.atan2(camera.x - this.group.position.x, camera.z - this.group.position.z);
  }
}
