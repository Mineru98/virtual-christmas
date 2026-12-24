import { Vector3 } from 'three';
import type { PoseData } from '../net/messages';
import type { Terrain } from '../world/terrain';
import { clipNames, type Avatar } from './avatar';
import { wrapAngle } from './motion';

/** 화면에 보여 주는 시점을 이만큼 늦춰서 메시지 간격을 메운다. */
const DELAY = 0.14;
const KEEP = 20;

interface Sample {
  at: number;
  x: number;
  z: number;
  heading: number;
  clip: number;
  item: number;
  size: number;
}

/** 상대에게서 받은 위치를 이어서 부드럽게 움직인다. */
export class RemotePlayer {
  readonly position = new Vector3();
  heading = 0;
  speed = 0;
  /** 마시멜로 막대를 들고 있으면 1 */
  item = 0;
  /** 굴리고 있는 눈덩이의 지름 */
  ballSize = 0;
  private readonly samples: Sample[] = [];
  private clock = 0;

  constructor(
    readonly avatar: Avatar,
    private readonly terrain: Terrain,
  ) {}

  receive([x, z, heading, clip, item, size]: PoseData): void {
    this.samples.push({ at: this.clock, x, z, heading, clip, item, size });
    if (this.samples.length > KEEP) this.samples.shift();
  }

  /** 연결이 끊기면 다음 접속 때 순간 이동하지 않도록 기록을 지운다. */
  clear(): void {
    this.samples.length = 0;
  }

  get active(): boolean {
    return this.samples.length > 0;
  }

  update(dt: number): void {
    this.clock += dt;
    this.avatar.update(dt);
    if (this.samples.length === 0) return;
    const now = this.clock - DELAY;
    while (this.samples.length > 2 && this.samples[1].at <= now) this.samples.shift();
    const [from, to = from] = this.samples;
    const span = to.at - from.at;
    const t = span > 0 ? Math.max(0, Math.min(1, (now - from.at) / span)) : 1;
    const x = from.x + (to.x - from.x) * t;
    const z = from.z + (to.z - from.z) * t;
    const jumped = Math.hypot(x - this.position.x, z - this.position.z) > 3;
    const ease = jumped ? 1 : 1 - Math.exp(-18 * dt);
    const beforeX = this.position.x;
    const beforeZ = this.position.z;
    this.position.x += (x - this.position.x) * ease;
    this.position.z += (z - this.position.z) * ease;
    this.position.y = this.terrain.heightAt(this.position.x, this.position.z);
    this.heading = wrapAngle(this.heading + wrapAngle(from.heading + wrapAngle(to.heading - from.heading) * t - this.heading) * ease);
    const moved = jumped ? 0 : Math.hypot(this.position.x - beforeX, this.position.z - beforeZ) / Math.max(dt, 1e-4);
    this.speed += (moved - this.speed) * (1 - Math.exp(-10 * dt));
    this.item = to.item;
    this.ballSize = to.size;
    this.avatar.setBase(clipNames[to.clip] ?? 'idle', this.speed);
    this.avatar.group.position.copy(this.position);
    this.avatar.group.rotation.y = this.heading;
  }
}
