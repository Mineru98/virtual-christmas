import { Vector2, Vector3 } from 'three';
import type { Terrain } from '../world/terrain';

const WALK_SPEED = 1.9;
const RUN_SPEED = 3.7;
const SKATE_SPEED = 5;
const RADIUS = 0.3;

export type Gait = 'idle' | 'walk' | 'run' | 'skate';

export const wrapAngle = (angle: number): number => Math.atan2(Math.sin(angle), Math.cos(angle));

/** 내 캐릭터의 위치와 방향을 계산한다. 방향 0은 +z(남쪽)를 바라보는 상태이다. */
export class Motion {
  readonly position = new Vector3();
  heading = Math.PI;
  speed = 0;
  gait: Gait = 'idle';
  /** 1보다 작으면 느리게 걷는다. 큰 눈덩이를 굴릴 때 사용한다. */
  speedLimit = 1;

  private readonly velocity = new Vector2();
  private readonly wish = new Vector2();

  constructor(private readonly terrain: Terrain) {}

  place(x: number, z: number, heading: number): void {
    this.position.set(x, this.terrain.heightAt(x, z), z);
    this.heading = heading;
    this.velocity.set(0, 0);
    this.speed = 0;
    this.gait = 'idle';
  }

  /** move는 화면 기준 방향이고 cameraYaw는 카메라가 바라보는 방향이다. */
  update(dt: number, move: Vector2, cameraYaw: number): void {
    const onIce = this.terrain.onIce(this.position.x, this.position.z);
    const amount = Math.min(1, move.length());
    const top = onIce ? SKATE_SPEED : amount > 0.82 ? RUN_SPEED : WALK_SPEED;
    const target = amount < 0.12 ? 0 : (onIce ? top * amount : amount > 0.82 ? top : top * (amount / 0.82)) * this.speedLimit;

    const sin = Math.sin(cameraYaw);
    const cos = Math.cos(cameraYaw);
    this.wish.set(move.y * sin - move.x * cos, move.y * cos + move.x * sin);
    if (this.wish.lengthSq() > 1e-6) this.wish.setLength(target);

    const response = onIce ? (target > 0 ? 1.7 : 0.55) : target > 0 ? 9 : 12;
    this.velocity.lerp(this.wish, 1 - Math.exp(-response * dt));

    const before = this.position.clone();
    this.position.x += this.velocity.x * dt;
    this.position.z += this.velocity.y * dt;
    this.terrain.resolve(this.position, RADIUS);
    const ground = this.terrain.heightAt(this.position.x, this.position.z);
    this.position.y += (ground - this.position.y) * (1 - Math.exp(-14 * dt));

    const moved = Math.hypot(this.position.x - before.x, this.position.z - before.z) / Math.max(dt, 1e-4);
    this.speed = Math.min(this.velocity.length(), moved);
    // 벽에 막히면 남은 속도도 줄여서 미끄러지는 느낌을 없앤다.
    if (this.velocity.length() > moved + 0.5) this.velocity.setLength(moved + 0.5);

    if (this.speed > 0.15) {
      const facing = Math.atan2(this.velocity.x, this.velocity.y);
      this.heading = wrapAngle(this.heading + wrapAngle(facing - this.heading) * (1 - Math.exp(-(onIce ? 5 : 11) * dt)));
    }
    this.gait = onIce && this.speed > 0.35 ? 'skate' : this.speed < 0.2 ? 'idle' : this.speed > 2.5 ? 'run' : 'walk';
  }
}
