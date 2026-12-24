import { Vector3 } from 'three';
import type { VillageEvent } from '../net/messages';
import { wrapAngle } from '../player/motion';
import { flatDistance, type Activity, type Prompt, type Quit, type Stage } from './activity';

const REACH = 1.9;
/** 답을 기다리는 사이 이보다 멀어졌으면 손을 잡지 않는다. */
const TOO_FAR = 3.5;
const SIDE_GAP = 0.7;
const TAKE_LEAD_SECONDS = 0.35;
const FOLLOW_RADIUS = 0.25;

/**
 * 손잡고 걷기. 앞장선 사람이 움직이면 다른 사람은 옆에서 따라간다.
 * 따라가던 사람이 조이스틱을 밀면 역할이 바뀐다.
 */
export class Hands implements Activity {
  /** 손을 잡고 있는 동안의 내 역할 */
  role: 'lead' | 'follow' | null = null;
  private side: 1 | -1 = 1;
  private pushing = 0;
  private waiting = 0;
  /** 하트를 함께 만들기 시작한 뒤 지난 시간. 만들고 있지 않으면 null이다. */
  private heart: number | null = null;
  private readonly goal = new Vector3();

  constructor(
    private readonly stage: Stage,
    private readonly ask: (name: string, answer: (yes: boolean) => void) => void,
  ) {}

  prompts(player: Vector3): Prompt[] {
    const { partner } = this.stage;
    if (!partner?.active || this.waiting > 0 || this.role) return [];
    const distance = flatDistance(player, partner.position);
    if (distance > REACH) return [];
    return [{ label: '손잡기', at: partner.position.clone().add(new Vector3(0, 1.85, 0)), distance, act: () => this.offer() }];
  }

  quit(): Quit | null {
    return this.role && { label: '손 놓기', act: () => this.letGo() };
  }

  private offer(): void {
    this.waiting = 12;
    this.stage.sync.sendEvent({ type: 'hands', step: 'ask' });
    this.stage.say(`${this.stage.partnerName} 님에게 손을 내밀었습니다.`);
  }

  onEvent(event: VillageEvent): void {
    if (event.type !== 'hands') return;
    switch (event.step) {
      case 'ask':
        this.ask(this.stage.partnerName, (yes) => {
          const { motion, partner, partnerName, say, sync } = this.stage;
          const near = partner !== null && flatDistance(motion.position, partner.position) < TOO_FAR;
          if (yes && !near) say(`${partnerName} 님이 멀리 있습니다. 가까이 가서 다시 손을 잡아 보세요.`);
          sync.sendEvent({ type: 'hands', step: yes && near ? 'accept' : 'decline' });
          if (yes && near) this.join('follow');
        });
        break;
      case 'accept':
        this.waiting = 0;
        this.join('lead');
        break;
      case 'decline':
        this.waiting = 0;
        this.stage.say(`${this.stage.partnerName} 님이 다음에 잡자고 합니다.`);
        break;
      case 'release':
        this.part();
        break;
      case 'lead':
        if (!this.role) break;
        this.role = 'follow';
        this.side = this.side === 1 ? -1 : 1;
        break;
    }
  }

  private join(role: 'lead' | 'follow'): void {
    const { motion, partner } = this.stage;
    if (!partner) return;
    this.role = role;
    // 두 사람이 서 있던 쪽을 그대로 유지해서 서로 지나쳐 자리를 바꾸지 않게 한다.
    const heading = role === 'lead' ? motion.heading : partner.heading;
    const leader = role === 'lead' ? motion.position : partner.position;
    const follower = role === 'lead' ? partner.position : motion.position;
    const across = (follower.x - leader.x) * Math.cos(heading) - (follower.z - leader.z) * Math.sin(heading);
    this.side = across >= 0 ? 1 : -1;
    this.stage.sound.sparkle();
    this.showHearts(1.5);
  }

  /** 두 사람 사이에 하트를 띄운다. */
  private showHearts(height: number): void {
    const { motion, partner, world } = this.stage;
    if (partner) world.hearts.emit(motion.position.clone().lerp(partner.position, 0.5), height);
  }

  letGo(): void {
    if (!this.role) return;
    this.stage.sync.sendEvent({ type: 'hands', step: 'release' });
    this.part();
  }

  private part(): void {
    this.role = null;
    this.waiting = 0;
  }

  /** 따라가는 동안에는 true를 돌려주고 내 위치를 직접 옮긴다. */
  follow(dt: number, pushed: number): boolean {
    const { motion, partner, sync } = this.stage;
    if (this.role !== 'follow' || !partner) return false;
    this.pushing = pushed > 0.4 ? this.pushing + dt : 0;
    if (this.pushing > TAKE_LEAD_SECONDS) {
      this.pushing = 0;
      this.role = 'lead';
      this.side = this.side === 1 ? -1 : 1;
      sync.sendEvent({ type: 'hands', step: 'lead' });
      return false;
    }
    const { heading, position } = partner;
    this.goal.set(position.x + Math.cos(heading) * SIDE_GAP * this.side, 0, position.z - Math.sin(heading) * SIDE_GAP * this.side);
    const before = motion.position.clone();
    const ease = 1 - Math.exp(-9 * dt);
    motion.position.x += (this.goal.x - motion.position.x) * ease;
    motion.position.z += (this.goal.z - motion.position.z) * ease;
    this.stage.world.terrain.resolve(motion.position, FOLLOW_RADIUS);
    motion.position.y = this.stage.world.terrain.heightAt(motion.position.x, motion.position.z);
    motion.speed = flatDistance(before, motion.position) / Math.max(dt, 1e-3);
    motion.heading = wrapAngle(motion.heading + wrapAngle(heading - motion.heading) * ease);
    const onIce = this.stage.world.terrain.onIce(motion.position.x, motion.position.z);
    motion.gait = motion.speed < 0.25 ? 'idle' : onIce ? 'skate' : motion.speed > 2.5 ? 'run' : 'walk';
    return true;
  }

  update(dt: number): void {
    this.waiting = Math.max(0, this.waiting - dt);
    const { me, partner } = this.stage;
    if (!partner) this.part();
    // 앞장선 사람의 왼쪽(+1)에 상대가 있으면 왼손을, 따라가는 사람은 반대쪽 손을 잡는다.
    const mySide = this.role === null ? null : (this.role === 'lead') === (this.side === 1) ? 'left' : 'right';
    me.holding = mySide;
    this.watchHeart(dt);
    if (partner) partner.avatar.holding = mySide === null ? null : mySide === 'left' ? 'right' : 'left';
  }

  /** 두 사람의 손끝이 맞닿으면 머리 위로 하트가 떠오른다. */
  private watchHeart(dt: number): void {
    const { me, partner } = this.stage;
    const together = partner !== null && me.clip.startsWith('heart') && partner.avatar.clip.startsWith('heart');
    if (!together) {
      this.heart = null;
      return;
    }
    const before = this.heart ?? 0;
    this.heart = before + dt;
    if (before < 0.5 && this.heart >= 0.5) this.showHearts(1.75);
  }
}
