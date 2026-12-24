export type Who = 'a' | 'b';

export type Profile = { name: string; who: Who; away: boolean };

export type OrnamentKind = 'bauble' | 'snowflake' | 'bell';

/** 가지 번호별로 [종류, 색 번호]를 저장한다. */
export type Ornaments = Record<string, [OrnamentKind, number]>;

export type LightMode = 'warm' | 'color' | 'twinkle';

export type Vec3 = [number, number, number];

/** 눈사람을 만드는 순서. parts는 붙인 장식의 개수이다. */
export type SnowmanState = { balls: number[]; parts: number };

export type VillageState = {
  lit: boolean;
  mode: LightMode;
  snowman: SnowmanState;
};

/** at은 보낸 시각이며, 편지를 구별하는 번호로도 쓴다. */
export type Letter = { text: string; at: number };

/** [x, z, 방향, 동작 번호, 마시멜로 막대를 들었으면 1, 굴리는 눈덩이의 지름] */
export type PoseData = [number, number, number, number, number, number];

/** 사진을 함께 찍도록 알려 주는 옆자리와 포즈 */
export type Together = { at: Vec3; heading: number; clip: string };

export type VillageEvent =
  | { type: 'snowball'; from: Vec3; velocity: Vec3 }
  | { type: 'splat'; at: Vec3; hit: boolean }
  | { type: 'bell' }
  | { type: 'switch'; side: 'left' | 'right'; down: boolean }
  | { type: 'lantern'; at: Vec3; wish: string }
  | { type: 'hands'; step: 'ask' | 'accept' | 'decline' | 'release' | 'lead' }
  | { type: 'pose'; clip: string }
  | ({ type: 'together' } & Together)
  | { type: 'treat' };

export type Message =
  /** id는 열려 있는 창마다 다른 번호이다. rank가 큰 쪽이 의견이 갈릴 때 결정권을 가진다. */
  | { t: 'hello'; id: string; rank: number; profile: Profile; ornaments: Ornaments; letters: Letter[]; version: number; village: VillageState }
  | { t: 'profile'; profile: Profile }
  | { t: 'pose'; d: PoseData }
  | { t: 'ornament'; id: string; value: [OrnamentKind, number] | null }
  | { t: 'letter'; letter: Letter }
  | { t: 'village'; version: number; village: VillageState }
  | { t: 'event'; event: VillageEvent };

export type LinkStatus =
  /** 상대를 기다리는 중 */
  | 'searching'
  | 'connected'
  /** 이미 두 명이 들어와 있음 */
  | 'full'
  /** 상대를 찾았지만 통신망이 직접 연결을 막음 */
  | 'blocked'
  /** 신호 서버에 접속하지 못함 */
  | 'offline';
