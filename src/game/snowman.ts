import { Group, Vector3, type Object3D } from 'three';
import type { VillageState } from '../net/messages';
import { createContactShadow } from '../world/contact-shadow';
import { flatDistance, type Activity, type Prompt, type Quit, type Stage } from './activity';

/** 아래부터 쌓는 눈덩이의 지름 */
const SIZES = [1, 0.74, 0.54];
const START_SIZE = 0.34;
const GROWTH = 0.048;
const REACH = 2.4;
const GROOVE_LENGTH = 0.2;
const UP = new Vector3(0, 1, 0);

const steps = ['눈과 입 붙이기', '코 붙이기', '단추 달기', '팔 꽂기', '목도리 두르기', '모자 씌우기'] as const;

type PartName = 'snowman-hat' | 'snowman-scarf' | 'snowman-nose' | 'snowman-coal' | 'snowman-arm' | 'snowball-large';

/** 눈덩이를 굴려서 키운 뒤 쌓고 꾸민다. 누가 만들어도 같은 눈사람이 완성된다. */
export class Snowman implements Activity {
  /** 굴리고 있는 눈덩이의 지름. 굴리지 않을 때는 0이다. */
  rolling = 0;
  private readonly body = new Group();
  private readonly shade = createContactShadow(2, 2, 0.85);
  /** 아직 만들지 않았을 때 놓아 두는 작은 눈덩이와 모자 */
  private readonly starter = new Group();
  private readonly mine: Group;
  private readonly theirs: Group;
  private readonly axis = new Vector3();
  private readonly point = new Vector3();
  private readonly spin = { mine: new Vector3(), theirs: new Vector3() };
  private pop = 1;

  constructor(private readonly stage: Stage) {
    this.mine = this.ball();
    this.theirs = this.ball();
    const { snowman } = stage.world.spots;
    this.body.position.copy(snowman);
    this.shade.position.add(snowman).setY(stage.world.terrain.heightAt(snowman.x, snowman.z) + 0.025);
    this.body.rotation.y = 0.35;
    const ball = this.part('snowball-large');
    ball.scale.setScalar(START_SIZE);
    ball.position.set(0.1, START_SIZE * 0.44, 0);
    const hat = this.part('snowman-hat');
    hat.position.set(-0.42, 0.02, 0.16);
    hat.rotation.set(0.16, 0.6, 0.1);
    this.starter.add(createContactShadow(0.7, 0.7, 0.8), ball, hat);
    this.starter.position.set(snowman.x, stage.world.terrain.heightAt(snowman.x, snowman.z), snowman.z);
    stage.world.group.add(this.body, this.shade, this.starter, this.mine, this.theirs);
  }

  /** 굴리는 눈덩이와 그 그림자. 눈덩이만 돌고 그림자는 바닥에 그대로 있다. */
  private ball(): Group {
    const shadow = createContactShadow(1.9, 1.9, 0.85);
    shadow.position.y = -0.46;
    const holder = new Group();
    holder.add(this.part('snowball-large'), shadow);
    holder.visible = false;
    return holder;
  }

  private part(name: PartName): Object3D {
    return this.stage.world.prop(name);
  }

  private get target(): number {
    return SIZES[this.stage.sync.village.snowman.balls.length] ?? 0;
  }

  prompts(player: Vector3): Prompt[] {
    const { snowman } = this.stage.sync.village;
    const spot = this.stage.world.spots.snowman;
    const distance = flatDistance(player, spot);
    const at = (height: number) => spot.clone().add(new Vector3(0, height, 0));
    if (this.rolling > 0) {
      if (this.rolling < this.target - 1e-3 || distance > REACH) return [];
      return [{ label: '눈사람에 올리기', at: at(1.6), distance: 0, act: () => this.place() }];
    }
    if (distance > REACH) return [];
    if (snowman.balls.length < SIZES.length) return [{ label: '눈덩이 굴리기', at: at(1.5), distance, act: () => this.startRolling() }];
    const step = steps[snowman.parts];
    return [{ label: step ?? '새 눈사람 만들기', at: at(2.75), distance, act: () => this.decorate() }];
  }

  quit(): Quit | null {
    return this.rolling > 0 ? { label: '눈덩이 내려놓기', act: () => this.stopRolling() } : null;
  }

  private startRolling(): void {
    this.stage.dropEverything();
    this.rolling = START_SIZE;
    this.stage.motion.speedLimit = 0.6;
    this.stage.say('걸어 다니면 눈덩이가 커집니다.');
  }

  stopRolling(): void {
    this.rolling = 0;
    this.stage.motion.speedLimit = 1;
  }

  private place(): void {
    const { sync, me, sound } = this.stage;
    const { balls } = sync.village.snowman;
    this.stopRolling();
    if (balls.length >= SIZES.length) return;
    me.playOnce('push');
    sound.splat(0.4);
    sync.updateVillage({ snowman: { balls: [...balls, SIZES[balls.length]], parts: 0 } });
  }

  private decorate(): void {
    const { sync, me, sound, say } = this.stage;
    const { balls, parts } = sync.village.snowman;
    if (parts >= steps.length) {
      sync.updateVillage({ snowman: { balls: [], parts: 0 } });
      return;
    }
    me.playOnce('reach');
    sync.updateVillage({ snowman: { balls, parts: parts + 1 } });
    if (parts + 1 === steps.length) {
      sound.sparkle();
      say('눈사람을 완성했습니다.');
    } else {
      sound.click();
    }
  }

  onVillage({ snowman }: VillageState, instant: boolean): void {
    this.body.clear();
    this.shade.visible = snowman.balls.length > 0;
    this.starter.visible = snowman.balls.length === 0;
    let height = 0;
    const centers: number[] = [];
    snowman.balls.forEach((size, i) => {
      const ball = this.part('snowball-large');
      const center = height + size * (i === 0 ? 0.44 : 0.4);
      ball.scale.setScalar(size);
      ball.position.y = center;
      ball.rotation.set(i * 1.3, i * 2.1, 0);
      this.body.add(ball);
      centers.push(center);
      height = center + size * 0.42;
    });
    if (snowman.balls.length === SIZES.length) this.dress(snowman.parts, centers);
    // 굴리는 사이에 상대가 마지막 눈덩이를 올렸으면 내 눈덩이는 놓을 곳이 없다.
    if (this.rolling > 0 && this.target === 0) {
      this.stopRolling();
      this.stage.say(`${this.stage.partnerName} 님이 마지막 눈덩이를 먼저 올렸습니다.`);
    }
    this.pop = instant ? 1 : 0;
  }

  private dress(parts: number, [, middle, head]: number[]): void {
    const put = (name: PartName, x: number, y: number, z: number, turn: [number, number, number] = [0, 0, 0]) => {
      const object = this.part(name);
      object.position.set(x, y, z);
      object.rotation.set(...turn);
      this.body.add(object);
    };
    const headRadius = SIZES[2] / 2;
    const chest = SIZES[1] / 2;
    /** 둥근 면 위의 (x, y)에 석탄을 박는다. */
    const press = (x: number, y: number, center: number, radius: number, size = 1) => {
      const coal = this.part('snowman-coal');
      const outward = new Vector3(x, y, Math.sqrt(radius ** 2 - x ** 2 - y ** 2));
      coal.position.copy(outward).multiplyScalar(0.96).add(new Vector3(0, center, 0));
      coal.quaternion.setFromUnitVectors(UP, outward.normalize());
      coal.scale.setScalar(size);
      this.body.add(coal);
    };
    if (parts >= 1) {
      for (const side of [-1, 1]) press(side * 0.088, 0.075, head, headRadius);
      for (const step of [-2, -1, 0, 1, 2]) press(step * 0.047, -0.1 + step * step * 0.0085, head, headRadius, 0.55);
    }
    if (parts >= 2) put('snowman-nose', 0, head, headRadius * 0.9);
    if (parts >= 3) for (const y of [0.13, 0, -0.14]) press(-0.02, y, middle, chest);
    if (parts >= 4) for (const side of [-1, 1]) put('snowman-arm', side * chest * 0.86, middle + 0.09, 0, [0, side > 0 ? -0.25 : Math.PI + 0.25, 0.36]);
    if (parts >= 5) put('snowman-scarf', 0, (middle + chest + head - headRadius) / 2 + 0.01, 0);
    if (parts >= 6) put('snowman-hat', 0.02, head + headRadius * 0.84, -0.01, [-0.08, 0, -0.1]);
  }

  update(dt: number): void {
    const { motion, partner, world } = this.stage;
    if (this.pop < 1) {
      this.pop = Math.min(1, this.pop + dt * 2.6);
      const bounce = 1 + 0.07 * Math.sin(this.pop * Math.PI * 2.5) * (1 - this.pop);
      this.body.scale.set(2 - bounce, bounce, 2 - bounce);
    }
    if (this.rolling > 0 && motion.speed > 0.1) {
      const before = this.rolling;
      this.rolling = Math.min(this.target, this.rolling + motion.speed * dt * GROWTH);
      if (before < this.target && this.rolling >= this.target) this.stage.say('눈덩이가 다 커졌습니다. 눈사람 자리로 굴려 가세요.');
    }
    this.roll(this.mine, this.rolling, motion.position, motion.heading, motion.speed, dt, this.spin.mine);
    if (partner) this.roll(this.theirs, partner.ballSize, partner.position, partner.heading, partner.speed, dt, this.spin.theirs);
    else this.theirs.visible = false;
    for (const ball of [this.mine, this.theirs]) {
      if (ball.visible) ball.position.y = world.terrain.heightAt(ball.position.x, ball.position.z) + ball.scale.x * 0.48;
    }
  }

  private roll(ball: Group, size: number, position: Vector3, heading: number, speed: number, dt: number, last: Vector3): void {
    ball.visible = size > 0;
    if (!ball.visible) return;
    const reach = 0.42 + size / 2;
    ball.scale.setScalar(size);
    ball.position.x = position.x + Math.sin(heading) * reach;
    ball.position.z = position.z + Math.cos(heading) * reach;
    ball.children[0].rotateOnWorldAxis(this.axis.set(Math.cos(heading), 0, -Math.sin(heading)), (speed * dt) / (size / 2));
    this.point.set(ball.position.x, 0, ball.position.z);
    const gap = this.point.distanceTo(last);
    if (gap < GROOVE_LENGTH) return;
    last.copy(this.point);
    if (gap > GROOVE_LENGTH * 3) return;
    const { grooves, terrain } = this.stage.world;
    grooves.stamp(this.point.x, terrain.heightAt(this.point.x, this.point.z), this.point.z, heading, size * 0.8, GROOVE_LENGTH * 2);
  }
}
