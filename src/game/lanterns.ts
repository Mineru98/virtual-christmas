import { CanvasTexture, DoubleSide, Mesh, ShaderMaterial, Vector3, type Matrix4, type MeshStandardMaterial, type Object3D, type Texture } from 'three';
import type { VillageEvent } from '../net/messages';
import { wishWriter } from '../ui/sheets';
import { outputChunk } from '../world/lighting';
import type { World } from '../world/world';
import { flatDistance, type Activity, type Prompt, type Stage } from './activity';

const REACH = 2.4;
const HOLD_SECONDS = 1;
const LIFE = 150;
const WATCH_SECONDS = 6.5;
const LIMIT = 24;
const HANDWRITING = "'Nanum Pen Script', 'Gowun Dodum', sans-serif";

interface PaperLantern {
  body: Object3D;
  ink: CanvasTexture;
  glow: { value: number };
}

interface Lantern extends PaperLantern {
  age: number;
  seed: number;
  start: Vector3;
}

/** 등불에 손글씨로 쓸 소원. 글씨가 있는 곳만 불투명하다. */
function inkTexture(wish: string): CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 256;
  const context = canvas.getContext('2d') as CanvasRenderingContext2D;
  const texture = new CanvasTexture(canvas);
  texture.anisotropy = 4;
  const write = () => {
    context.clearRect(0, 0, 512, 256);
    context.textAlign = 'center';
    context.textBaseline = 'middle';
    let size = 150;
    do {
      context.font = `${size}px ${HANDWRITING}`;
      size -= 6;
    } while (context.measureText(wish).width > 480 && size > 40);
    context.fillText(wish, 256, 128);
    texture.needsUpdate = true;
  };
  write();
  // 상대 휴대폰에서는 손글씨 글꼴이 아직 없을 수 있으므로 받은 뒤에 다시 쓴다.
  void document.fonts.load(`40px ${HANDWRITING}`, wish).then(write);
  return texture;
}

/** 안에서 촛불이 비치는 한지. 앞쪽(+Z)에 글씨가 놓이고, 글씨가 있는 곳은 빛이 덜 새어 나온다. */
function paperMaterial(paper: Texture | null, ink: Texture, glow: { value: number }, place: Matrix4): ShaderMaterial {
  return new ShaderMaterial({
    side: DoubleSide,
    uniforms: { uPaper: { value: paper }, uInk: { value: ink }, uGlow: glow, uPlace: { value: place } },
    vertexShader: /* glsl */ `
uniform mat4 uPlace;
varying vec2 vUv;
varying vec3 vPlace;
void main() {
  vUv = uv;
  vPlace = (uPlace * vec4(position, 1.0)).xyz;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`,
    fragmentShader: /* glsl */ `
uniform sampler2D uPaper, uInk;
uniform float uGlow;
varying vec2 vUv;
varying vec3 vPlace;
void main() {
  vec3 color = texture2D(uPaper, vUv).rgb * uGlow;
  // 등불을 감싸는 각도를 글씨의 가로 위치로 쓴다.
  vec2 at = vec2(atan(vPlace.x, vPlace.z) / 1.9 + 0.5, (vPlace.y - 0.19) / 0.3);
  float ink = texture2D(uInk, at).a * step(abs(at.x - 0.5), 0.5) * step(abs(at.y - 0.5), 0.5);
  if (gl_FrontFacing) color *= 1.0 - ink * 0.88;
  gl_FragColor = vec4(color, 1.0);
  ${outputChunk}
}`,
  });
}

function createLantern(world: World, wish: string): PaperLantern {
  const body = world.prop('wish-lantern');
  const ink = inkTexture(wish);
  const glow = { value: 0 };
  body.updateMatrixWorld(true);
  body.traverse((node) => {
    if (node instanceof Mesh) node.material = paperMaterial((node.material as MeshStandardMaterial).emissiveMap, ink, glow, node.matrixWorld.clone());
  });
  return { body, ink, glow };
}

/** 등불 자리에 세워 두는 등불의 위치(m)와 크기 */
const DISPLAY: [number, number, number][] = [
  [-1.15, -0.5, 0.92],
  [-0.62, -1.02, 0.7],
  [1.1, -0.72, 0.84],
];

export class Lanterns implements Activity {
  private readonly flying: Lantern[] = [];
  private watching: { lantern: Lantern; left: number } | null = null;
  private readonly look = { position: new Vector3(), target: new Vector3() };
  private readonly display: PaperLantern[];

  constructor(private readonly stage: Stage) {
    const { world } = stage;
    const spot = world.spots.lantern;
    this.display = DISPLAY.map(([x, z, size], i) => {
      const lantern = createLantern(world, '');
      lantern.body.position.set(spot.x + x, world.terrain.heightAt(spot.x + x, spot.z + z), spot.z + z);
      lantern.body.scale.setScalar(size);
      lantern.body.rotation.y = i * 2.1;
      world.group.add(lantern.body);
      return lantern;
    });
  }

  prompts(player: Vector3): Prompt[] {
    const spot = this.stage.world.spots.lantern;
    const distance = flatDistance(player, spot);
    if (distance > REACH || this.watching) return [];
    return [{ label: '소원 등불 띄우기', at: spot.clone().add(new Vector3(0, 1.8, 0)), distance, act: () => this.write() }];
  }

  private write(): void {
    this.stage.open((close) =>
      wishWriter((wish) => {
        close();
        this.release(wish);
      }, close),
    );
  }

  private release(wish: string): void {
    const { me, motion, sync, sound, rig } = this.stage;
    me.playOnce('release');
    // 트리를 바라보며 띄우고, 뒤에서 살짝 비켜난 곳에서 등불이 트리 위로 떠오르는 모습을 본다.
    const away = new Vector3(motion.position.x, 0, motion.position.z).normalize();
    const aside = new Vector3(away.z, 0, -away.x);
    motion.heading = Math.atan2(-away.x, -away.z);
    const at = motion.position.clone().addScaledVector(away, -0.42).add(new Vector3(0, 0.72, 0));
    this.look.position.copy(at).addScaledVector(away, 3.5).addScaledVector(aside, 0.75).setY(motion.position.y + 0.85);
    this.look.target.copy(at);
    const lantern = this.launch(at, wish, this.look.position);
    sync.sendEvent({ type: 'lantern', at: [at.x, at.y, at.z], wish });
    sound.sparkle();
    this.watching = { lantern, left: WATCH_SECONDS };
    rig.shot = this.look;
  }

  onEvent(event: VillageEvent): void {
    if (event.type !== 'lantern') return;
    this.launch(new Vector3(...event.at), event.wish, this.stage.engine.camera.position);
    this.stage.sound.sparkle();
    this.stage.say(`${this.stage.partnerName} 님이 소원 등불을 띄웠습니다.`);
  }

  /** 글씨가 viewer를 향하도록 띄운다. */
  private launch(at: Vector3, wish: string, viewer: Vector3): Lantern {
    const { body, ink, glow } = createLantern(this.stage.world, wish);
    body.position.copy(at);
    body.rotation.y = Math.atan2(viewer.x - at.x, viewer.z - at.z);
    this.stage.world.group.add(body);
    const lantern = { body, ink, glow, age: 0, seed: Math.random() * 10, start: at.clone() };
    this.flying.push(lantern);
    if (this.flying.length > LIMIT) this.remove(this.flying[0]);
    return lantern;
  }

  private remove(lantern: Lantern): void {
    this.flying.splice(this.flying.indexOf(lantern), 1);
    this.stage.world.group.remove(lantern.body);
    lantern.ink.dispose();
    lantern.body.traverse((node) => {
      if (node instanceof Mesh) (node.material as ShaderMaterial).dispose();
    });
  }

  update(dt: number, time: number): void {
    this.display.forEach(({ glow }, i) => (glow.value = 1.7 + 0.16 * Math.sin(time * 7 + i * 2.6) + 0.1 * Math.sin(time * 13 + i)));
    for (const lantern of [...this.flying]) {
      lantern.age += dt;
      const air = Math.max(0, lantern.age - HOLD_SECONDS);
      const climb = air < 4 ? 0.09 * air * air : 1.44 + (air - 4) * 0.72;
      const { body, seed, start } = lantern;
      body.position.set(
        start.x + Math.sin(time * 0.5 + seed) * Math.min(1, air * 0.08) + air * 0.045,
        start.y + climb,
        start.z + Math.cos(time * 0.42 + seed) * Math.min(1, air * 0.08) - air * 0.07,
      );
      body.rotation.z = Math.sin(time * 0.8 + seed) * 0.05;
      const flicker = 1 + 0.09 * Math.sin(time * 9 + seed * 7) + 0.06 * Math.sin(time * 17 + seed);
      lantern.glow.value = 2.3 * flicker * Math.min(1, lantern.age * 2.5);
      if (lantern.age > LIFE) this.remove(lantern);
    }
    if (!this.watching) return;
    this.watching.left -= dt;
    this.look.target.lerp(this.watching.lantern.body.position, 1 - Math.exp(-3 * dt));
    if (this.watching.left > 0 && this.stage.motion.speed < 0.6) return;
    this.watching = null;
    if (this.stage.rig.shot === this.look) this.stage.rig.shot = null;
  }
}
