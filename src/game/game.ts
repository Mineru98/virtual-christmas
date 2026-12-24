import { Vector3 } from 'three';
import { keepAwake } from '../core/awake';
import type { Engine } from '../core/engine';
import type { Sound } from '../core/sound';
import { createInvite, inviteUrl, parseInvite, type Invite } from '../net/invite';
import type { LinkStatus, OrnamentKind, PoseData, Profile, Together, VillageEvent, Who } from '../net/messages';
import { openLink } from '../net/link';
import { shareLink } from '../net/share';
import { Sync } from '../net/sync';
import type { Transport } from '../net/transport';
import { clipNames, type Avatar, type ClipName } from '../player/avatar';
import { CameraRig, type Shot } from '../player/camera-rig';
import { Input } from '../player/input';
import { Motion, wrapAngle } from '../player/motion';
import { RemotePlayer } from '../player/remote';
import { prefersReducedMotion } from '../ui/dom';
import { HudView } from '../ui/hud';
import type { LobbyView } from '../ui/lobby';
import { photoResult, PhotoView } from '../ui/photo';
import { ShelfView, type ShelfItem } from '../ui/shelf';
import { createOrnamentSample, ornamentColors } from '../world/ornaments';
import { renderThumbnails } from '../world/thumbnails';
import type { World } from '../world/world';
import type { Activity, Prompt, Quit, Stage } from './activity';
import { Bell } from './bell';
import { Campfire } from './campfire';
import { DecorateMode } from './decorate';
import { Hands } from './hands';
import { Lanterns } from './lanterns';
import { Letters } from './letters';
import { PhotoMode } from './photo-mode';
import { Snowballs } from './snowballs';
import { Snowman } from './snowman';
import { TreeSwitch } from './tree-switch';

type Mode = 'lobby' | 'walk' | 'decorate' | 'photo' | 'sheet';

const SEND_INTERVAL = 0.08;
const HEARTBEAT = 1;
const LOBBY_Z = 15;
/** 입장 화면에서 캐릭터의 발밑에 비워 두는 높이(px). 성별 버튼과 이름 입력란이 들어간다. */
const LOBBY_FOOTER = 146;
const TREE_REACH = 8.2;
const POSE_HOLD_SECONDS = 6;

const shelfChoices: [OrnamentKind, number, string][] = [
  ['bauble', 0, '빨간색 구슬'],
  ['bauble', 1, '금색 구슬'],
  ['snowflake', 3, '흰색 눈꽃'],
  ['bell', 1, '금색 종'],
  ['bauble', 2, '하늘색 구슬'],
  ['bauble', 4, '초록색 구슬'],
  ['snowflake', 1, '금색 눈꽃'],
  ['bell', 0, '빨간색 종'],
  ['bauble', 5, '분홍색 구슬'],
];

const statusText: Record<Exclude<LinkStatus, 'connected'>, [string, string]> = {
  searching: ['상대를 기다리는 중', '초대 링크 다시 보내기'],
  full: ['이미 두 명이 있는 방입니다', '다른 창을 닫아 주세요'],
  blocked: ['연결하지 못했습니다', 'Wi-Fi에 연결한 뒤 다시 들어와 주세요'],
  offline: ['인터넷 연결을 확인해 주세요', '연결되면 자동으로 다시 찾습니다'],
};

const other = (who: Who): Who => (who === 'a' ? 'b' : 'a');

interface Play {
  activities: Activity[];
  fire: Campfire;
  hands: Hands;
  letters: Letters;
  photo: PhotoMode;
  snowballs: Snowballs;
  snowman: Snowman;
}

export class Game {
  private mode: Mode = 'lobby';
  private readonly input: Input;
  private readonly motion: Motion;
  private readonly rig: CameraRig;
  private readonly decorate: DecorateMode;
  private readonly hud: HudView;
  private readonly shelf: ShelfView;
  private readonly photoView: PhotoView;
  private readonly lobbyShot: Shot = { position: new Vector3(), target: new Vector3() };
  private readonly point = new Vector3();
  private readonly strides = { me: 0, partner: 0 };
  private who: Who;
  private sync: Sync | null = null;
  private play: Play | null = null;
  private invite: Invite | null = null;
  private remote: RemotePlayer | null = null;
  private held: ClipName | null = null;
  private heldFor = Infinity;
  private walkTo: { at: Vector3; heading: number } | null = null;
  private sinceSend = 0;
  private lastSent = '';
  private hasDecorated = false;

  constructor(
    private readonly engine: Engine,
    private readonly world: World,
    private readonly avatars: Record<Who, Avatar>,
    private readonly sound: Sound,
    private readonly lobby: LobbyView,
    private readonly ui: HTMLElement,
    canvas: HTMLCanvasElement,
    who: Who,
    private readonly connect: (invite: Invite) => Transport = openLink,
  ) {
    this.who = who;
    this.input = new Input(canvas);
    this.motion = new Motion(world.terrain);
    this.rig = new CameraRig(engine.camera, world.terrain, this.input);
    this.decorate = new DecorateMode(engine, world, this.input);
    this.hud = new HudView({
      onPartner: () => void this.shareAgain(),
      onPhoto: () => this.startPhoto(),
      onLetter: () => this.play?.letters.write(),
      onMute: (muted) => (sound.muted = muted),
      onThrow: () => this.throwSnowball(),
    });
    this.shelf = new ShelfView(this.shelfItems(), () => this.leaveDecorate(), () => this.hangInMiddle());
    this.photoView = new PhotoView({
      onPose: (pose) => {
        this.play?.photo.pose(pose);
        this.heldFor = Infinity;
      },
      onShoot: () => void this.shoot(),
      onClose: () => this.leavePhoto(),
    });
    ui.append(this.hud.overlay);
    this.input.onStick = (stick) => this.hud.setStick(stick);
    this.input.onTap = (x, y) => this.tap(x, y);
    this.standInLobby();
    engine.scene.add(avatars.a.group, avatars.b.group);
    engine.onUpdate((dt, time) => this.update(dt, time));
  }

  private shelfItems(): ShelfItem[] {
    const samples = shelfChoices.map(([kind, color]) => createOrnamentSample(kind, ornamentColors[color], this.world.ornaments.shapes));
    const images = renderThumbnails(this.engine.renderer, this.engine.scene.environment, samples);
    return shelfChoices.map(([kind, color, label], i) => ({ kind, color, label, image: images[i] }));
  }

  // 입장

  pick(who: Who): void {
    this.who = who;
    this.avatars[who].playOnce('wave');
  }

  private standInLobby(): void {
    this.world.tree.setLit(true, true);
    for (const [who, side] of [['a', -1], ['b', 1]] as const) {
      const { group } = this.avatars[who];
      group.position.set(side * 0.6, this.world.terrain.heightAt(side * 0.6, LOBBY_Z), LOBBY_Z);
      group.rotation.y = -side * 0.12;
    }
    this.rig.shot = this.lobbyShot;
    this.input.canMove = false;
  }

  /** 입장 버튼을 누른 직후에 호출한다. 공유 창과 소리는 사용자의 조작 안에서만 시작할 수 있다. */
  enter(name: string): void {
    this.sound.unlock();
    keepAwake();
    const invited = parseInvite(location.hash);
    this.invite = invited ?? createInvite();
    const hostKey = `village:host:${this.invite.room}`;
    const host = !invited || localStorage.getItem(hostKey) === '1';
    if (!invited) {
      localStorage.setItem(hostKey, '1');
      history.replaceState(null, '', inviteUrl(this.invite));
      void this.shareAgain();
    }

    const sync = new Sync(this.connect(this.invite), this.invite.room, host, { name, who: this.who, away: false });
    this.sync = sync;
    this.play = this.createPlay(sync);
    sync.events.on('status', () => this.showPartner());
    sync.events.on('partner', (partner) => this.onPartner(partner));
    sync.events.on('me', (me) => this.changeCharacter(me.who));
    sync.events.on('pose', (pose) => this.remote?.receive(pose));
    sync.events.on('event', (event) => this.onEvent(event));
    sync.events.on('ornaments', () => this.showOrnaments(true));
    sync.events.on('village', () => this.showVillage(false));
    document.addEventListener('visibilitychange', () => sync.setProfile({ away: document.hidden }));
    this.showOrnaments(false);
    this.showVillage(true);

    const spawn = this.world.spots[this.who === 'a' ? 'spawn-a' : 'spawn-b'];
    this.motion.place(spawn.x, spawn.z, Math.PI);
    this.avatars[other(this.who)].group.visible = false;
    this.rig.shot = null;
    this.input.canMove = true;
    this.mode = 'walk';
    this.lobby.element.replaceWith(this.hud.element);
    this.showPartner();
    this.hud.showHint();
  }

  private createPlay(sync: Sync): Play {
    const stage = this.createStage(sync);
    const fire = new Campfire(stage);
    const hands = new Hands(stage, (name, answer) => this.askHands(name, answer));
    const letters = new Letters(stage);
    const snowballs = new Snowballs(stage, () => this.hud.splat());
    const snowman = new Snowman(stage);
    const activities = [hands, new TreeSwitch(stage), new Bell(stage), snowballs, fire, snowman, new Lanterns(stage), letters];
    return { activities, fire, hands, letters, photo: new PhotoMode(stage, this.input), snowballs, snowman };
  }

  /** 놀거리에 필요한 기능만 묶어서 넘긴다. 캐릭터와 상대는 바뀔 수 있으므로 getter로 읽는다. */
  private createStage(sync: Sync): Stage {
    const game = this;
    return {
      engine: this.engine,
      world: this.world,
      sound: this.sound,
      motion: this.motion,
      rig: this.rig,
      sync,
      get me() {
        return game.avatars[game.who];
      },
      get partner() {
        return game.remote?.active ? game.remote : null;
      },
      get partnerName() {
        return sync.partner?.name ?? '상대';
      },
      get held() {
        return game.held;
      },
      say: (text) => this.hud.say(text),
      hold: (clip) => {
        this.held = clip;
        this.heldFor = Infinity;
        this.hud.hideHint();
      },
      join: (pose) => this.joinPose(pose),
      dropEverything: () => this.dropEverything(),
      open: (build) => this.openSheet(build),
    };
  }

  // 상대

  private async shareAgain(): Promise<void> {
    if (!this.invite || this.sync?.partner) return;
    if (this.sync?.status === 'full') {
      this.hud.say('이 링크를 연 다른 창을 닫으면 자동으로 연결됩니다.');
      return;
    }
    const result = await shareLink(inviteUrl(this.invite));
    if (result === 'copied') this.hud.say('초대 링크를 복사했습니다. 상대에게 붙여 넣어 보내 주세요.');
    if (result === 'failed') this.hud.say('링크를 복사하지 못했습니다. 주소창의 주소를 보내 주세요.');
  }

  private showPartner(): void {
    const { sync } = this;
    if (!sync) return;
    if (sync.partner) {
      const { name, away } = sync.partner;
      this.hud.setPartner({ name, status: away ? '잠시 자리를 비웠습니다' : '접속 중', connected: !away });
      return;
    }
    const [name, status] = statusText[sync.status === 'connected' ? 'searching' : sync.status];
    this.hud.setPartner({ name, status, connected: false });
  }

  private onPartner(partner: Profile | null): void {
    this.showPartner();
    if (!partner) {
      this.remote = null;
      this.avatars[other(this.who)].group.visible = false;
      return;
    }
    const isNew = !this.remote;
    const avatar = this.avatars[partner.who];
    if (this.remote?.avatar !== avatar) this.remote = new RemotePlayer(avatar, this.world.terrain);
    if (!isNew) return;
    this.hud.say(`${partner.name} 님이 들어왔습니다.`);
    this.sound.sparkle();
  }

  private changeCharacter(who: Who): void {
    this.who = who;
    this.avatars[who].group.visible = true;
    this.hud.say('상대가 같은 캐릭터를 골라서 다른 캐릭터로 바꾸었습니다.');
  }

  private onEvent(event: VillageEvent): void {
    if (event.type === 'pose') {
      const clip = clipNames.find((name) => name === event.clip);
      if (clip) this.remote?.avatar.playOnce(clip);
    }
    if (event.type === 'together') this.joinPose(event);
    for (const activity of this.play?.activities ?? []) activity.onEvent?.(event);
  }

  /** 손잡기 요청을 보여 준다. 편지를 쓰거나 트리를 장식하는 중이면 방해하지 않고 알림만 띄운다. */
  private askHands(name: string, answer: (accepted: boolean) => void): void {
    const busy = () => this.mode === 'decorate' || this.mode === 'sheet';
    const text = `${name} 님이 손을 내밀었습니다.`;
    if (busy()) {
      this.hud.say(text);
      answer(false);
      return;
    }
    this.hud.ask(text, '손잡기', '다음에', (accepted) => {
      const joins = accepted && !busy();
      if (joins) this.dropEverything();
      answer(joins);
    });
  }

  /** 하던 일을 멈추고 두 손을 비운다. */
  private dropEverything(): void {
    this.play?.fire.stand();
    this.play?.snowman.stopRolling();
    this.play?.hands.letGo();
    this.held = null;
    this.walkTo = null;
  }

  /** 상대가 부르면 옆자리로 가서 함께 포즈를 취한다. 둘이 동시에 부르면 한 사람만 옮겨 간다. */
  private joinPose({ at, heading, clip: name }: Together): void {
    const busy = this.held !== null && !(this.held.startsWith('heart') && !this.sync?.host);
    const clip = clipNames.find((candidate) => candidate === name);
    if (busy || !clip || (this.mode !== 'walk' && this.mode !== 'photo')) return;
    this.walkTo = { at: new Vector3(...at), heading };
    this.held = clip;
    this.heldFor = POSE_HOLD_SECONDS;
    if (this.mode === 'photo') this.play?.photo.face(heading);
  }

  // 마을 상태

  private showOrnaments(animate: boolean): void {
    const ornaments = this.sync?.ornaments ?? {};
    const added = this.world.ornaments.sync(ornaments, animate);
    this.world.dots.setTaken(ornaments);
    if (animate && added.length > 0) this.sound.ornament();
  }

  private showVillage(instant: boolean): void {
    if (!this.sync) return;
    const { village } = this.sync;
    const wasLit = this.world.tree.isLit;
    this.world.tree.mode = village.mode;
    this.world.tree.setLit(village.lit, instant);
    if (!instant && village.lit && !wasLit) this.sound.sparkle();
    for (const activity of this.play?.activities ?? []) activity.onVillage?.(village, instant);
  }

  // 화면 전환

  private swapView(from: HTMLElement, to: HTMLElement): void {
    if (from.isConnected) from.replaceWith(to);
    else this.ui.prepend(to);
  }

  private startDecorate(): void {
    if (this.mode !== 'walk') return;
    this.dropEverything();
    this.mode = 'decorate';
    this.input.canMove = false;
    this.decorate.start(this.motion.position);
    this.rig.shot = this.decorate.shot;
    this.world.dots.points.visible = true;
    this.avatars[this.who].group.visible = false;
    this.swapView(this.hud.element, this.shelf.element);
    this.shelf.select(0);
    if (!this.hasDecorated) this.hud.say('장식을 고르고 빛나는 자리를 눌러 보세요.');
    this.hasDecorated = true;
  }

  private leaveDecorate(): void {
    this.world.dots.points.visible = false;
    this.avatars[this.who].group.visible = true;
    this.rig.yaw = this.decorate.angle + Math.PI;
    this.backToWalk(this.shelf.element);
  }

  private startPhoto(): void {
    if (!this.play || this.mode !== 'walk') return;
    this.dropEverything();
    this.mode = 'photo';
    this.input.canMove = false;
    this.play.photo.start();
    this.rig.shot = this.play.photo.shot;
    this.swapView(this.hud.element, this.photoView.element);
  }

  private leavePhoto(): void {
    this.held = null;
    this.rig.yaw = wrapAngle(this.motion.heading + Math.PI);
    this.motion.heading = this.rig.yaw;
    this.backToWalk(this.photoView.element);
  }

  private backToWalk(view: HTMLElement): void {
    this.mode = 'walk';
    this.input.canMove = true;
    this.rig.shot = null;
    this.swapView(view, this.hud.element);
  }

  private async shoot(): Promise<void> {
    const image = await this.engine.capture(this.photoView.frame.getBoundingClientRect());
    this.photoView.blink();
    this.sound.click();
    const result = photoResult(image, () => {
      result.remove();
      this.photoView.element.hidden = false;
      this.photoView.shutter.focus({ preventScroll: true });
    });
    this.photoView.element.hidden = true;
    this.hud.overlay.before(result);
    result.querySelector<HTMLElement>('.primary')?.focus({ preventScroll: true });
  }

  private openSheet(build: (close: () => void) => HTMLElement): boolean {
    if (this.mode !== 'walk') return false;
    const opener = document.activeElement;
    const element = build(() => {
      this.mode = 'walk';
      this.input.canMove = true;
      this.swapView(element, this.hud.element);
      this.hud.restoreFocus(opener);
    });
    this.mode = 'sheet';
    this.input.reset();
    this.input.canMove = false;
    this.swapView(this.hud.element, element);
    element.querySelector<HTMLElement>('input, textarea, .primary')?.focus({ preventScroll: true });
    return true;
  }

  // 조작

  private throwSnowball(): void {
    if (!this.play || this.held || this.play.snowman.rolling > 0) return;
    this.play.snowballs.throw();
  }

  private tap(x: number, y: number): void {
    if (this.mode !== 'decorate' || !this.sync) return;
    const result = this.decorate.tap(x, y, this.sync, this.shelf.selected);
    if (result === 'hung') this.sync.sendEvent({ type: 'pose', clip: 'reach' });
    if (result === 'theirs') this.hud.say('상대가 단 장식은 뗄 수 없습니다.');
  }

  private hangInMiddle(): void {
    if (this.sync && this.decorate.hangInMiddle(this.sync, this.shelf.selected)) this.sync.sendEvent({ type: 'pose', clip: 'reach' });
  }

  // 매 프레임

  private update(dt: number, time: number): void {
    if (this.mode === 'lobby') this.updateLobby(dt, time);
    else this.updateMe(dt);
    this.updatePartner(dt);
    for (const activity of this.play?.activities ?? []) activity.update(dt, time);
    this.rig.update(dt, this.motion.position, this.motion.heading, this.motion.speed, this.remote?.active ? this.remote.position : null);
    this.world.update(dt, time, this.engine.camera.position, this.motion.position);
    if (this.mode === 'walk') this.updatePrompt();
  }

  private updateLobby(dt: number, time: number): void {
    const lean = this.who === 'a' ? -0.16 : 0.16;
    const { camera } = this.engine;
    const height = window.innerHeight;
    const back = camera.aspect > 1 && height > 600 ? 8.4 : 6.5;
    // 화면 크기와 방향이 달라도 발밑의 버튼이 캐릭터를 가리지 않도록 시선의 높이를 맞춘다.
    const feet = Math.atan((1 - (2 * LOBBY_FOOTER) / height) * Math.tan((camera.fov * Math.PI) / 360));
    const tilt = feet - Math.atan(1.6 / back);
    const sway = prefersReducedMotion() ? 0 : Math.sin(time * 0.16) * 0.7;
    this.lobbyShot.position.set(sway + lean, 1.6, LOBBY_Z + back);
    this.lobbyShot.target.set(lean, 1.6 + Math.tan(tilt) * 10, LOBBY_Z + back - 10);
    for (const who of ['a', 'b'] as const) {
      this.avatars[who].update(dt);
      const screen = this.engine.project(this.point.copy(this.avatars[who].group.position));
      if (screen) this.lobby.movePick(who, screen.x, screen.y + 6);
    }
  }

  private updateMe(dt: number): void {
    const avatar = this.avatars[this.who];
    const clip = this.move(dt);
    avatar.setBase(clip, this.motion.speed);
    avatar.update(dt);
    avatar.group.position.copy(this.motion.position);
    avatar.group.rotation.y = this.motion.heading;
    this.sound.setSkating(this.motion.gait === 'skate' ? this.motion.speed : 0);
    this.sendPose(dt, clip);
  }

  /** 지금 상황에 맞게 위치를 옮기고, 재생할 동작을 돌려준다. */
  private move(dt: number): ClipName {
    const { motion, play } = this;
    if (this.mode === 'decorate') {
      this.decorate.update(dt);
      const { angle } = this.decorate;
      const before = this.point.copy(motion.position);
      motion.place(Math.sin(angle) * 5.3, Math.cos(angle) * 5.3, angle + Math.PI);
      motion.speed = before.distanceTo(motion.position) / Math.max(dt, 1e-3);
      return motion.speed > 0.4 ? 'walk' : 'idle';
    }
    if (this.mode === 'photo') play?.photo.update();
    if (this.mode !== 'walk') this.input.move.set(0, 0);

    const pushed = this.input.move.length();
    if (this.held) {
      this.heldFor -= dt;
      if (this.heldFor <= 0 || (this.mode === 'walk' && pushed > 0.45)) this.release();
    }
    if (this.walkTo) this.stepAside(dt);
    if (this.held) {
      motion.speed = 0;
      return this.held;
    }
    if (!play?.hands.follow(dt, pushed)) {
      motion.update(dt, this.input.move, this.rig.yaw);
      if (this.mode === 'walk') {
        this.leavePrints('me', motion.position, motion.heading, motion.speed, dt);
        if (motion.speed > 0.4) this.hud.guide();
      }
    }
    return play && play.snowman.rolling > 0 && motion.speed > 0.15 ? 'roll' : motion.gait;
  }

  private release(): void {
    if (this.play?.fire.seat !== null) this.play?.fire.stand();
    this.held = null;
    this.walkTo = null;
  }

  /** 사진을 찍을 때 상대가 알려 준 자리로 짧게 옮겨 간다. */
  private stepAside(dt: number): void {
    if (!this.walkTo) return;
    const ease = 1 - Math.exp(-6 * dt);
    this.motion.position.lerp(this.walkTo.at, ease);
    this.motion.heading = wrapAngle(this.motion.heading + wrapAngle(this.walkTo.heading - this.motion.heading) * ease);
    if (this.motion.position.distanceTo(this.walkTo.at) < 0.02) this.walkTo = null;
  }

  private updatePartner(dt: number): void {
    const { remote } = this;
    if (!remote) return;
    remote.update(dt);
    remote.avatar.group.visible = remote.active;
    this.leavePrints('partner', remote.position, remote.heading, remote.speed, dt);
  }

  private sendPose(dt: number, clip: ClipName): void {
    this.sinceSend += dt;
    if (!this.sync || this.sinceSend < SEND_INTERVAL) return;
    const round = (v: number) => Math.round(v * 100) / 100;
    const { position, heading } = this.motion;
    const pose: PoseData = [round(position.x), round(position.z), round(heading), clipNames.indexOf(clip), this.play?.fire.item ?? 0, round(this.play?.snowman.rolling ?? 0)];
    const key = pose.join();
    if (key === this.lastSent && this.sinceSend < HEARTBEAT) return;
    this.lastSent = key;
    this.sinceSend = 0;
    this.sync.sendPose(pose);
  }

  private leavePrints(whose: 'me' | 'partner', position: Vector3, heading: number, speed: number, dt: number): void {
    if (speed < 0.3 || this.world.terrain.onIce(position.x, position.z)) return;
    const stride = speed > 2.5 ? 1 : 0.62;
    const before = this.strides[whose];
    const after = before + (speed * dt) / stride;
    this.strides[whose] = after;
    if (Math.floor(before) === Math.floor(after)) return;
    const side = Math.floor(after) % 2 === 0 ? 0.095 : -0.095;
    const x = position.x + Math.cos(heading) * side;
    const z = position.z - Math.sin(heading) * side;
    this.world.prints.stamp(x, this.world.terrain.heightAt(x, z), z, heading + Math.PI);
    if (whose === 'me') this.sound.footstep('snow', speed > 2.5 ? 1 : 0.7);
  }

  private updatePrompt(): void {
    // 상대에게 답하는 중이거나, 등불을 바라보는 것처럼 정해진 구도를 보여 줄 때는 버튼을 숨긴다.
    const { play } = this;
    this.hud.canThrow = this.held === null && play?.snowman.rolling === 0;
    if (!play || this.hud.asking || (this.rig.shot && play.fire.seat === null)) {
      this.hud.setPrompt(null);
      this.hud.setSide(null);
      return;
    }
    const at = this.motion.position;
    const prompts = play.activities.filter((activity) => activity !== play.hands).flatMap((activity) => activity.prompts(at));
    const tree = this.treePrompt();
    if (tree) prompts.push(tree);
    const nearest = prompts.reduce<Prompt | null>((best, prompt) => (!best || prompt.distance < best.distance ? prompt : best), null);
    const [hand] = play.hands.prompts(at);
    const quit = play.activities.reduce<Quit | null>((found, activity) => found ?? activity.quit?.() ?? null, null);

    // 놀거리와 손잡기를 함께 할 수 있는 곳에서는 놀거리를 원래 자리에, 손잡기를 보조 자리에 보여 준다.
    const main = nearest ?? hand;
    const side = quit ?? (nearest && hand ? hand : null);
    this.hud.setSide(side?.label ?? null, side?.act);
    if (!main) {
      this.hud.setPrompt(null);
      return;
    }
    const screen = this.engine.project(main.at, 64) ?? { x: window.innerWidth / 2, y: window.innerHeight * 0.4 };
    this.hud.setPrompt(main.label, screen.x, screen.y, main.act);
  }

  private treePrompt(): Prompt | null {
    const { x, z } = this.motion.position;
    const fromTree = Math.hypot(x, z);
    if (this.held || fromTree > TREE_REACH) return null;
    const at = new Vector3((x * 4.1) / fromTree, 2.5, (z * 4.1) / fromTree);
    return { label: '트리 장식하기', at, distance: fromTree - 4, act: () => this.startDecorate() };
  }

  /** 화면 캡처와 자동 테스트에서만 사용한다. */
  get debug() {
    const { mode, motion, rig, sync, play, remote } = this;
    return { mode, motion, rig, sync, play, remote, startDecorate: () => this.startDecorate(), startPhoto: () => this.startPhoto() };
  }
}
