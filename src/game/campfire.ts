import { Color, Group, Mesh, Vector3, type MeshStandardMaterial } from 'three';
import type { VillageEvent } from '../net/messages';
import { wrapAngle } from '../player/motion';
import { lighting } from '../world/lighting';
import type { World } from '../world/world';
import { flatDistance, type Activity, type Prompt, type Quit, type Stage } from './activity';

const REACH = 2.1;
const PERFECT: [number, number] = [5, 8];
const BURNT = 11;
/** 막대를 수평에서 들어 올리는 각도 */
const STICK_LIFT = 0.2;
/** 다 구운 뒤 두 사람의 얼굴을 보여 주는 시간(초) */
const REST_SECONDS = 2.6;
/** 모닥불 바로 앞이라 빛이 매우 강하다. 마시멜로가 하얗게 날아가지 않도록 색을 어둡게 잡는다. */
const NEAR_FIRE = 0.22;

/** 구운 시간(초)에 따른 마시멜로 색 */
const toastColors: [number, string][] = [
  [0, '#fbf4ea'],
  [3, '#f6dfb4'],
  [5, '#d99a4e'],
  [8, '#a4602a'],
  [BURNT, '#1d1410'],
];

/** 마시멜로를 꽂은 나뭇가지. 원점은 손잡이 쪽 끝이고 +Y로 뻗는다. */
function createStick(world: World) {
  const twig = world.prop('marshmallow-stick');
  const candy = world.prop('marshmallow');
  const paint = new Color('#fbf4ea').multiplyScalar(NEAR_FIRE);
  candy.traverse((node) => {
    if (!(node instanceof Mesh)) return;
    // 두 사람의 마시멜로가 따로 구워지도록 재질을 나누고 색만 함께 쓴다.
    const material = (node.material as MeshStandardMaterial).clone();
    material.color = paint;
    node.material = material;
  });
  candy.position.y = 0.82;
  const group = new Group();
  group.add(twig, candy);
  group.visible = false;
  return { group, paint };
}

/** 모닥불 앞에 앉아서 마시멜로를 굽는다. */
export class Campfire implements Activity {
  /** 앉아 있는 자리의 번호. 서 있으면 null이다. */
  seat: number | null = null;
  private roasting = false;
  private toasted = 0;
  private treat = false;
  private rest = 0;
  private readonly promptAt = new Vector3();
  private readonly fire = lighting.uFirePos.value;
  private readonly mine: ReturnType<typeof createStick>;
  private readonly theirs: ReturnType<typeof createStick>;
  private readonly stick: Group;
  private readonly colorA = new Color();
  private readonly colorB = new Color();

  constructor(private readonly stage: Stage) {
    this.mine = createStick(stage.world);
    this.theirs = createStick(stage.world);
    this.stick = this.mine.group;
    this.theirs.paint.set('#d99a4e').multiplyScalar(NEAR_FIRE);
  }

  /** 상대 화면에 보낼 값. 막대를 들고 있으면 1이다. */
  get item(): number {
    return this.stick.visible ? 1 : 0;
  }

  prompts(player: Vector3): Prompt[] {
    if (this.seat !== null) {
      const at = this.promptAt;
      if (this.roasting) return [{ label: '마시멜로 꺼내기', at, distance: 0, act: () => this.takeOut() }];
      if (this.treat && this.stage.partner?.active) {
        return [{ label: `${this.stage.partnerName} 님에게 주기`, at, distance: 0, act: () => this.give() }];
      }
      return [{ label: '마시멜로 굽기', at, distance: 0, act: () => this.roast() }];
    }
    const seat = this.freeSeat(player);
    if (seat === null) return [];
    const spot = this.stage.world.seats[seat];
    return [{ label: '모닥불 앞에 앉기', at: spot.clone().add(new Vector3(0, 1.4, 0)), distance: flatDistance(player, spot), act: () => this.sit(seat) }];
  }

  quit(): Quit | null {
    return this.seat === null ? null : { label: '일어나기', act: () => this.stand() };
  }

  private freeSeat(player: Vector3): number | null {
    const { partner, world } = this.stage;
    let free: number | null = null;
    let nearest = REACH;
    for (const [index, spot] of world.seats.entries()) {
      if (partner?.active && flatDistance(partner.position, spot) < 0.45) continue;
      const distance = flatDistance(player, spot);
      if (distance >= nearest) continue;
      nearest = distance;
      free = index;
    }
    return free;
  }

  private sit(index: number): void {
    const { world, motion } = this.stage;
    const spot = world.seats[index];
    this.stage.dropEverything();
    this.seat = index;
    motion.place(spot.x, spot.z, Math.atan2(this.fire.x - spot.x, this.fire.z - spot.z));
    this.stage.hold('sit');
    this.view(index, 'scenery');
  }

  /** 앉아 있는 동안의 구도. scenery는 두 사람 너머의 트리를, faces는 모닥불 건너편에서 두 사람의 얼굴을 본다. */
  private view(seat: number, kind: 'scenery' | 'faces'): void {
    const { world, rig } = this.stage;
    // 0번과 1번, 2번과 3번 자리가 같은 벤치에 있다.
    const middle = world.seats[seat].clone().lerp(world.seats[seat ^ 1], 0.5);
    middle.y = world.terrain.heightAt(middle.x, middle.z);
    const toFire = Math.atan2(this.fire.x - middle.x, this.fire.z - middle.z);
    const from = (angle: number, ahead: number, height: number) => middle.clone().add(new Vector3(Math.sin(angle) * ahead, height, Math.cos(angle) * ahead));
    this.rest = 0;
    if (kind === 'faces') {
      rig.shot = { position: from(toFire + 0.32, 3.9, 1.5), target: from(toFire, 0.62, 0.84) };
      this.promptAt.copy(from(toFire, 0, 1.95));
      return;
    }
    // 모닥불과 트리의 사이를 바라본다. 조금 높은 곳이어야 머리 위로 모닥불이 보인다.
    const angle = toFire + wrapAngle(Math.atan2(-middle.x, -middle.z) - toFire) * 0.68;
    rig.shot = { position: from(angle, -3.9, 2.45), target: from(angle, 4, 1.35) };
    this.promptAt.copy(this.fire).setY(this.fire.y + 1.7);
  }

  stand(): void {
    if (this.seat === null) return;
    this.seat = null;
    this.roasting = false;
    this.treat = false;
    this.rest = 0;
    this.stick.visible = false;
    this.stage.rig.shot = null;
    this.stage.hold(null);
  }

  private roast(): void {
    if (this.seat !== null) this.view(this.seat, 'faces');
    // 덜 익어서 꺼낸 마시멜로는 이어서 굽고, 다 구웠거나 태웠으면 새것으로 시작한다.
    if (!this.stick.visible || this.treat) this.toasted = 0;
    this.roasting = true;
    this.treat = false;
    this.stick.visible = true;
    this.stage.me.attach(this.stick, 'right');
    this.stage.hold('roast');
  }

  private takeOut(): void {
    this.roasting = false;
    this.rest = REST_SECONDS;
    this.stage.hold('sit');
    if (this.toasted < PERFECT[0]) {
      this.stage.say('아직 덜 익었습니다. 조금 더 구워 보세요.');
    } else if (this.toasted > PERFECT[1]) {
      this.stage.say('너무 오래 구웠습니다. 다시 구워 보세요.');
      this.stick.visible = false;
    } else {
      this.treat = true;
      if (this.stage.partner?.active) this.rest = 0;
      this.stage.sound.sparkle();
      this.stage.say('노릇하게 잘 구워졌습니다.');
    }
  }

  private give(): void {
    this.treat = false;
    this.rest = REST_SECONDS;
    this.stick.visible = false;
    this.stage.sync.sendEvent({ type: 'treat' });
    if (this.stage.partner) this.stage.world.hearts.emit(this.stage.partner.position, 1.15);
    this.stage.say(`${this.stage.partnerName} 님에게 마시멜로를 건넸습니다.`);
  }

  onEvent(event: VillageEvent): void {
    if (event.type !== 'treat') return;
    this.stage.sound.sparkle();
    this.stage.world.hearts.emit(this.stage.motion.position, this.seat === null ? 1.5 : 1.15);
    this.stage.say(`${this.stage.partnerName} 님이 구운 마시멜로를 건넸습니다.`);
  }

  update(dt: number): void {
    const distance = flatDistance(this.stage.motion.position, this.fire);
    this.stage.sound.setFire(1 / (1 + (distance / 3.2) ** 2));
    this.holdSticks();
    if (this.rest > 0) {
      this.rest -= dt;
      if (this.rest <= 0 && this.seat !== null) this.view(this.seat, 'scenery');
    }
    if (!this.roasting) return;
    const before = this.toasted;
    this.toasted += dt;
    if (before < PERFECT[0] && this.toasted >= PERFECT[0]) this.stage.say('노릇해지고 있습니다.');
    const next = toastColors.findIndex(([at]) => at > this.toasted);
    const [toAt, to] = toastColors[next === -1 ? toastColors.length - 1 : next];
    const [fromAt, from] = toastColors[Math.max(0, next === -1 ? toastColors.length - 1 : next - 1)];
    const t = toAt === fromAt ? 1 : (this.toasted - fromAt) / (toAt - fromAt);
    this.mine.paint.copy(this.colorA.set(from).lerp(this.colorB.set(to), Math.min(1, t))).multiplyScalar(NEAR_FIRE);
  }

  private holdSticks(): void {
    const { partner } = this.stage;
    const holding = partner?.item === 1;
    if (partner && holding && !this.theirs.group.visible) partner.avatar.attach(this.theirs.group, 'right');
    this.theirs.group.visible = holding;
    if (partner && holding) partner.avatar.pointForward(this.theirs.group, STICK_LIFT);
    if (this.stick.visible) this.stage.me.pointForward(this.stick, STICK_LIFT);
  }
}
