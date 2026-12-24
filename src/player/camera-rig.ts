import { Vector3, type PerspectiveCamera } from 'three';
import type { Terrain } from '../world/terrain';
import type { Input } from './input';
import { wrapAngle } from './motion';

export interface Shot {
  position: Vector3;
  target: Vector3;
}

const LOOK_SPEED = 0.0052;
const AUTO_TURN_DELAY = 1.3;
const HEAD_HEIGHT = 1.2;
/** 좁은 곳에서도 캐릭터의 뒤통수에 붙지 않도록 남기는 거리의 비율 */
const MIN_CLEARANCE = 0.35;

/** 트리 잎이 차지하는 원뿔의 반지름 */
const foliageRadius = (y: number): number => (y < 0.9 ? 0 : 4.6 * Math.max(0, 1 - (y - 0.9) / 11.4));

/** 캐릭터를 따라가는 3인칭 카메라. shot을 지정하면 그 구도로 부드럽게 옮긴다. */
export class CameraRig {
  yaw = Math.PI;
  pitch = -0.1;
  distance = 4.4;
  shot: Shot | null = null;

  private readonly position = new Vector3();
  private readonly target = new Vector3();
  private readonly goal = new Vector3();
  private readonly goalTarget = new Vector3();
  private sinceLook = 10;
  private settled = false;

  constructor(
    private readonly camera: PerspectiveCamera,
    private readonly terrain: Terrain,
    private readonly input: Input,
  ) {}

  /** 다음 프레임에 중간 과정 없이 바로 목표 구도로 옮긴다. */
  snap(): void {
    this.settled = false;
  }

  update(dt: number, focus: Vector3, heading: number, speed: number, partner: Vector3 | null): void {
    if (this.shot) {
      this.goal.copy(this.shot.position);
      this.goalTarget.copy(this.shot.target);
    } else {
      this.follow(dt, focus, heading, speed, partner);
    }
    const ease = this.settled ? 1 - Math.exp(-(this.shot ? 3.2 : 9) * dt) : 1;
    this.settled = true;
    this.position.lerp(this.goal, ease);
    this.target.lerp(this.goalTarget, ease);
    this.camera.position.copy(this.position);
    this.camera.lookAt(this.target);
  }

  private follow(dt: number, focus: Vector3, heading: number, speed: number, partner: Vector3 | null): void {
    const { look } = this.input;
    if (look.lengthSq() > 0) {
      this.yaw = wrapAngle(this.yaw - look.x * LOOK_SPEED);
      this.pitch = Math.max(-0.62, Math.min(0.42, this.pitch + look.y * LOOK_SPEED * 0.8));
      look.set(0, 0);
      this.sinceLook = 0;
    }
    this.sinceLook += dt;
    const turn = wrapAngle(heading - this.yaw);
    if (speed > 0.4 && this.sinceLook > AUTO_TURN_DELAY && Math.abs(turn) < 2.3) {
      this.yaw = wrapAngle(this.yaw + turn * (1 - Math.exp(-0.9 * dt)));
    }

    this.goalTarget.set(focus.x, focus.y + HEAD_HEIGHT, focus.z);
    let distance = this.distance;
    if (partner) {
      const gap = Math.hypot(partner.x - focus.x, partner.z - focus.z);
      if (gap < 5) {
        // 상대가 가까이 있으면 두 사람이 함께 보이도록 가운데로 옮긴다.
        const weight = 0.5 * (1 - Math.max(0, gap - 2.5) / 2.5);
        this.goalTarget.x += (partner.x - focus.x) * Math.min(0.5, weight);
        this.goalTarget.z += (partner.z - focus.z) * Math.min(0.5, weight);
        distance += Math.min(2, gap * 0.62);
      }
    }

    const flat = Math.cos(this.pitch) * distance;
    const height = 0.55 - Math.sin(this.pitch) * distance;
    const x = this.goalTarget.x - Math.sin(this.yaw) * flat;
    const z = this.goalTarget.z - Math.cos(this.yaw) * flat;
    const clear = Math.max(MIN_CLEARANCE, this.terrain.clearance(this.goalTarget.x, this.goalTarget.z, x, z, 0.35));
    this.goal.set(
      this.goalTarget.x + (x - this.goalTarget.x) * clear,
      this.goalTarget.y + height * (0.4 + 0.6 * clear),
      this.goalTarget.z + (z - this.goalTarget.z) * clear,
    );
    this.goal.y = Math.max(this.goal.y, this.terrain.heightAt(this.goal.x, this.goal.z) + 0.35);
    this.keepOutOfTree();

    // 트리에 가까워지면 위쪽까지 보이도록 시선을 올린다. 가로 화면은 위아래가 좁아서 많이 올리면 캐릭터가 잘린다.
    const rise = this.camera.aspect < 1 ? 1.5 : 0.4;
    const fromTree = Math.hypot(focus.x, focus.z);
    const facingTree = Math.max(0, -(Math.sin(this.yaw) * focus.x + Math.cos(this.yaw) * focus.z) / Math.max(fromTree, 1));
    this.goalTarget.y += facingTree * Math.max(0, 1 - Math.abs(fromTree - 11) / 11) * rise;
  }

  private keepOutOfTree(): void {
    const radius = foliageRadius(this.goal.y);
    const distance = Math.hypot(this.goal.x, this.goal.z);
    if (distance >= radius || distance < 1e-3) return;
    this.goal.x *= radius / distance;
    this.goal.z *= radius / distance;
  }
}
