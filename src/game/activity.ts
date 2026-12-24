import type { Vector3 } from 'three';
import type { Engine } from '../core/engine';
import type { Sound } from '../core/sound';
import type { Together, VillageEvent, VillageState } from '../net/messages';
import type { Sync } from '../net/sync';
import type { Avatar, ClipName } from '../player/avatar';
import type { CameraRig } from '../player/camera-rig';
import type { Motion } from '../player/motion';
import type { RemotePlayer } from '../player/remote';
import type { World } from '../world/world';

/** 가까이 있는 대상 옆에 띄우는 행동 버튼 */
export interface Prompt {
  label: string;
  at: Vector3;
  distance: number;
  act: () => void;
}

/** 하고 있는 일을 그만두는 행동. 화면 아래의 보조 버튼에 항상 보인다. */
export type Quit = Pick<Prompt, 'label' | 'act'>;

/** 놀거리들이 함께 쓰는 게임 기능 */
export interface Stage {
  readonly engine: Engine;
  readonly world: World;
  readonly sound: Sound;
  readonly motion: Motion;
  readonly rig: CameraRig;
  readonly sync: Sync;
  readonly me: Avatar;
  readonly partner: RemotePlayer | null;
  readonly partnerName: string;
  say(text: string): void;
  /** 걷기 대신 유지하고 있는 동작 */
  readonly held: ClipName | null;
  /** 걷기 대신 정해진 동작을 유지한다. null이면 다시 걷는다. */
  hold(clip: ClipName | null): void;
  /** 상대의 옆자리로 가서 함께 포즈를 취한다. */
  join(pose: Together): void;
  /** 하던 일을 멈추고 두 손을 비운다. 앉기나 눈덩이 굴리기처럼 새로운 일을 시작할 때 부른다. */
  dropEverything(): void;
  /** 화면 전체를 쓰는 창을 연다. 이미 다른 화면이 열려 있으면 build를 부르지 않고 false를 돌려준다. */
  open(build: (close: () => void) => HTMLElement): boolean;
}

export interface Activity {
  prompts(player: Vector3): Prompt[];
  /** 하고 있는 일을 그만두는 행동. 하고 있지 않으면 null이다. */
  quit?(): Quit | null;
  update(dt: number, time: number): void;
  onEvent?(event: VillageEvent): void;
  onVillage?(village: VillageState, instant: boolean): void;
}

export const flatDistance = (a: Vector3, b: Vector3): number => Math.hypot(a.x - b.x, a.z - b.z);
