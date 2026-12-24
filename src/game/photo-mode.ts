import { Vector3 } from 'three';
import type { Vec3 } from '../net/messages';
import type { Shot } from '../player/camera-rig';
import type { Input } from '../player/input';
import type { PhotoPose } from '../ui/photo';
import { flatDistance, type Stage } from './activity';

const TOGETHER_RANGE = 8;
const DISTANCE = 5.1;
const PAIR_GAP = 0.7;

/** heading을 바라보는 사람의 왼쪽 옆자리. 정면에서 찍으면 화면 오른쪽이 된다. */
const beside = ({ x, y, z }: Vector3, heading: number): Vec3 => [x + Math.cos(heading) * PAIR_GAP, y, z - Math.sin(heading) * PAIR_GAP];

/** 트리를 배경으로 캐릭터의 앞모습을 찍는다. 화면을 끌면 카메라가 캐릭터 주위를 돈다. */
export class PhotoMode {
  readonly shot: Shot = { position: new Vector3(), target: new Vector3() };
  private angle = 0;
  private height = 1.15;
  private readonly focus = new Vector3();

  constructor(
    private readonly stage: Stage,
    private readonly input: Input,
  ) {}

  start(): void {
    const { position } = this.stage.motion;
    this.angle = Math.atan2(position.x, position.z);
    this.height = 1.15;
    this.stage.motion.heading = this.angle;
    this.update();
  }

  /** 상대와 같은 쪽에서 찍도록 카메라를 돌린다. */
  face(heading: number): void {
    this.angle = heading;
  }

  update(): void {
    const { motion, partner } = this.stage;
    this.angle -= this.input.look.x * 0.0045;
    this.height = Math.max(0.5, Math.min(2.6, this.height + this.input.look.y * 0.006));
    this.input.look.set(0, 0);
    this.focus.copy(motion.position);
    if (partner && flatDistance(partner.position, motion.position) < 3) this.focus.lerp(partner.position, 0.5);
    this.shot.position.set(this.focus.x + Math.sin(this.angle) * DISTANCE, this.focus.y + this.height, this.focus.z + Math.cos(this.angle) * DISTANCE);
    this.shot.target.set(this.focus.x, this.focus.y + 1.3, this.focus.z);
  }

  /** 하트는 둘이 함께 만든다. 상대가 먼저 만들고 있으면 그 옆으로 가고, 아니면 상대를 옆자리로 부른다. */
  pose(pose: PhotoPose): void {
    const { me, motion, partner, sync, hold, join, held } = this.stage;
    if (pose === 'heart' && held === 'heart-right') return;
    const near = partner !== null && flatDistance(partner.position, motion.position) <= TOGETHER_RANGE;
    if (pose === 'heart' && near && partner.avatar.clip === 'heart-left') {
      join({ at: beside(partner.position, partner.heading), heading: partner.heading, clip: 'heart-right' });
      return;
    }
    motion.heading = this.angle;
    if (pose !== 'heart') {
      hold(null);
      me.playOnce(pose);
      sync.sendEvent({ type: 'pose', clip: pose });
      return;
    }
    hold('heart-left');
    if (near) sync.sendEvent({ type: 'together', at: beside(motion.position, this.angle), heading: this.angle, clip: 'heart-right' });
  }
}
