import { Vector3 } from 'three';
import type { VillageEvent } from '../net/messages';
import type { Shot } from '../player/camera-rig';
import { flatDistance, type Activity, type Prompt, type Stage } from './activity';

const REACH = 2;
/** 줄을 당긴 뒤 종탑을 올려다보는 시간(초) */
const LOOK_UP_SECONDS = 3.6;

export class Bell implements Activity {
  private angle = 0;
  private velocity = 0;
  private shot: Shot | null = null;
  private lookUp = 0;

  constructor(private readonly stage: Stage) {}

  prompts(player: Vector3): Prompt[] {
    const spot = this.stage.world.spots.bell;
    const distance = flatDistance(player, spot);
    if (distance > REACH) return [];
    return [{ label: '종 울리기', at: spot.clone().add(new Vector3(0, 1.7, 0)), distance, act: () => this.pull() }];
  }

  private pull(): void {
    this.stage.me.playOnce('pull');
    this.stage.sync.sendEvent({ type: 'bell' });
    this.ring();
    this.watch();
  }

  /** 줄을 당기는 모습과 흔들리는 종이 한 화면에 들어오도록 광장 쪽에서 올려다본다. */
  private watch(): void {
    const { rig, world, engine } = this.stage;
    const bell = world.part('bell')?.getWorldPosition(new Vector3());
    if (!bell) return;
    const { bell: spot } = world.spots;
    const away = spot.clone().multiplyScalar(-1).setY(0).normalize();
    const back = engine.camera.aspect < 1 ? 7.6 : 12.4;
    this.shot = {
      position: spot.clone().addScaledVector(away, back).setY(1.15),
      target: spot.clone().lerp(bell, 0.5).setY(4.1),
    };
    this.lookUp = LOOK_UP_SECONDS;
    rig.shot = this.shot;
  }

  private stopWatching(): void {
    if (this.stage.rig.shot === this.shot) this.stage.rig.shot = null;
    this.shot = null;
  }

  onEvent(event: VillageEvent): void {
    if (event.type === 'bell') this.ring();
  }

  private ring(): void {
    this.velocity += this.velocity >= 0 ? 3.4 : -3.4;
    const distance = flatDistance(this.stage.motion.position, this.stage.world.spots.bell);
    this.stage.sound.bell(1 / (1 + (distance / 16) ** 2));
  }

  update(dt: number): void {
    if (this.shot) {
      this.lookUp -= dt;
      if (this.lookUp <= 0 || this.stage.motion.speed > 0.6) this.stopWatching();
    }
    this.velocity += (-9 * this.angle - 0.55 * this.velocity) * dt;
    this.angle += this.velocity * dt;
    const bell = this.stage.world.part('bell');
    if (bell) bell.rotation.x = this.angle;
    const rope = this.stage.world.part('bell-rope');
    if (rope) rope.position.y = (rope.userData.restY ??= rope.position.y) - Math.max(0, this.angle) * 0.22;
  }
}
