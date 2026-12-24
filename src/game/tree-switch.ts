import { Vector3 } from 'three';
import type { LightMode, VillageEvent } from '../net/messages';
import { flatDistance, type Activity, type Prompt, type Stage } from './activity';

type Side = 'left' | 'right';

const REACH = 1.7;
const TOGETHER_SECONDS = 4;
const nextMode: Record<LightMode, LightMode | null> = { warm: 'color', color: 'twinkle', twinkle: null };

/** 트리 양쪽의 스위치. 두 사람이 있으면 양쪽을 함께 눌러야 불이 켜진다. */
export class TreeSwitch implements Activity {
  private readonly pressed: Record<Side, number> = { left: -Infinity, right: -Infinity };
  private readonly swing: Record<Side, number> = { left: 0, right: 0 };
  private clock = 0;

  constructor(private readonly stage: Stage) {}

  prompts(player: Vector3): Prompt[] {
    const { world, sync } = this.stage;
    const { lit, mode } = sync.village;
    const label = !lit ? '트리 불 켜기' : nextMode[mode] ? '트리 불빛 바꾸기' : '트리 불 끄기';
    return (['left', 'right'] as const).flatMap((side) => {
      const spot = world.spots[`switch-${side}`];
      const distance = flatDistance(player, spot);
      if (distance > REACH) return [];
      return [{ label, at: spot.clone().add(new Vector3(0, 1.5, 0)), distance: distance - 1, act: () => this.press(side) }];
    });
  }

  private press(side: Side): void {
    const { sync, me, sound, partner } = this.stage;
    me.playOnce('push');
    sound.click();
    this.swing[side] = 1;
    sync.sendEvent({ type: 'switch', side, down: true });
    const { lit, mode } = sync.village;
    if (lit) {
      const next = nextMode[mode];
      sync.updateVillage(next ? { mode: next } : { lit: false, mode: 'warm' });
      return;
    }
    if (!partner) {
      this.light();
      return;
    }
    this.pressed[side] = this.clock;
    if (!this.checkTogether()) this.stage.say(`${this.stage.partnerName} 님도 반대쪽 스위치를 누르면 불이 켜집니다.`);
  }

  onEvent(event: VillageEvent): void {
    if (event.type !== 'switch') return;
    this.swing[event.side] = 1;
    this.stage.sound.click();
    if (this.stage.sync.village.lit) return;
    this.pressed[event.side] = this.clock;
    if (!this.checkTogether()) this.stage.say(`${this.stage.partnerName} 님이 스위치를 눌렀습니다. 반대쪽 스위치를 함께 눌러 주세요.`);
  }

  private checkTogether(): boolean {
    if (Math.abs(this.pressed.left - this.pressed.right) > TOGETHER_SECONDS) return false;
    this.pressed.left = -Infinity;
    this.pressed.right = -Infinity;
    this.stage.say('함께 트리에 불을 켰습니다.');
    // 두 휴대폰이 동시에 바꾸지 않도록 초대한 쪽만 상태를 바꾼다.
    if (this.stage.sync.host) this.light();
    return true;
  }

  private light(): void {
    this.stage.sync.updateVillage({ lit: true, mode: 'warm' });
  }

  update(dt: number): void {
    this.clock += dt;
    for (const side of ['left', 'right'] as const) {
      this.swing[side] = Math.max(0, this.swing[side] - dt * 1.8);
      const lever = this.stage.world.part(`switch-${side}`);
      if (lever) lever.rotation.x = -0.6 + 1.2 * Math.sin(this.swing[side] * Math.PI);
    }
  }
}
