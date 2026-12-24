import {
  CircleGeometry,
  Color,
  DirectionalLight,
  Group,
  HemisphereLight,
  Mesh,
  MeshBasicMaterial,
  PMREMGenerator,
  PointLight,
  Scene,
  SphereGeometry,
  Vector3,
  type Texture,
  type WebGLRenderer,
} from 'three';
import { lighting } from './lighting';
import { createSky } from './sky';

const LAMP_RADIUS = 14.5;

const lampPositions: Vector3[] = Array.from({ length: 8 }, (_, i) => {
  const angle = ((22.5 + 45 * i) * Math.PI) / 180;
  return new Vector3(Math.cos(angle) * LAMP_RADIUS, 3.2, -Math.sin(angle) * LAMP_RADIUS);
});

/** 장식과 캐릭터에 비칠 주변 풍경을 작은 장면으로 만들어 굽는다. */
export function bakeEnvironment(renderer: WebGLRenderer): Texture {
  const scene = new Scene();
  scene.add(createSky(() => 100));
  const snow = new Mesh(new CircleGeometry(200, 48).rotateX(-Math.PI / 2), new MeshBasicMaterial({ color: new Color('#6e5a66') }));
  snow.position.y = -1.6;
  scene.add(snow);
  const glow = (position: Vector3, radius: number, color: string, intensity: number) => {
    const ball = new Mesh(new SphereGeometry(radius, 12, 8), new MeshBasicMaterial({ color: new Color(color).multiplyScalar(intensity) }));
    ball.position.copy(position);
    scene.add(ball);
  };
  for (const position of lampPositions) glow(position, 0.7, '#ffae57', 16);
  for (let i = 0; i < 12; i++) {
    const angle = (i / 12) * Math.PI * 2 + 0.2;
    glow(new Vector3(Math.cos(angle) * 21, 1.4 + (i % 3) * 1.1, Math.sin(angle) * 21), 0.9, '#ff9a3f', 7);
  }
  const generator = new PMREMGenerator(renderer);
  const { texture } = generator.fromScene(scene, 0.015, 0.1, 500);
  generator.dispose();
  return texture;
}

/** 캐릭터, 장식, 소품처럼 움직이는 물체만 비추는 조명. 마을은 라이트맵을 쓰므로 영향을 받지 않는다. */
export class DynamicLights {
  readonly group = new Group();
  private readonly tree = new PointLight('#ffffff', 0, 26, 1.3);
  private readonly fire = new PointLight('#ff7a2a', 0, 13, 1.5);
  private readonly lamp = new PointLight('#ffa347', 13, 9, 1.6);
  private readonly moon = new DirectionalLight('#aaa3e0', 0.55);
  /** 트리를 등지고 서도 얼굴이 보이도록 카메라 쪽에서 비추는 약한 빛 */
  private readonly fill = new DirectionalLight('#ffd2a6', 0.7);

  constructor(private readonly lamps: Vector3[]) {
    this.tree.position.set(0, 3.4, 0);
    this.moon.position.copy(lighting.uMoonDir.value).multiplyScalar(20);
    this.group.add(new HemisphereLight('#8a7bb0', '#c08a70', 0.9), this.moon, this.fill, this.fill.target, this.tree, this.fire, this.lamp);
  }

  update(time: number, focus: Vector3, camera: Vector3): void {
    this.fill.position.copy(camera);
    this.fill.target.position.copy(focus);
    this.tree.color.copy(lighting.uTree.value);
    this.tree.intensity = 26;
    const flicker = 0.82 + 0.12 * Math.sin(time * 11) + 0.08 * Math.sin(time * 23.7 + 1.3);
    this.fire.intensity = 17 * flicker;
    this.fire.position.copy(lighting.uFirePos.value).setY(lighting.uFirePos.value.y + 0.6);
    lighting.uFire.value.set('#ff7a2a').multiplyScalar(2.4 * flicker);
    const [first] = this.lamps;
    if (!first) return;
    let nearest = first;
    for (const position of this.lamps) if (position.distanceToSquared(focus) < nearest.distanceToSquared(focus)) nearest = position;
    this.lamp.position.copy(nearest);
  }
}
