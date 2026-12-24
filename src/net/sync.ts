import { Emitter } from '../core/emitter';
import type { Letter, LinkStatus, Message, Ornaments, PoseData, Profile, VillageEvent, VillageState, Who } from './messages';
import type { Transport } from './transport';

export interface SyncEvents {
  status: LinkStatus;
  partner: Profile | null;
  /** 내 캐릭터가 상대와 겹쳐서 바뀌었을 때 */
  me: Profile;
  ornaments: void;
  /** 새 편지가 도착했을 때 */
  letters: void;
  village: VillageState;
  pose: PoseData;
  event: VillageEvent;
}

interface Saved {
  mine: Ornaments;
  theirs: Ornaments;
  version: number;
  village: VillageState;
  /** 받은 편지와 보낸 편지. 상대가 없을 때 쓴 편지는 다음에 만났을 때 전달된다. */
  inbox: Letter[];
  outbox: Letter[];
  /** 마지막으로 읽은 편지의 시각 */
  readAt: number;
}

/** 보관하는 편지의 수 */
const LETTERS_KEPT = 20;

const emptyVillage: VillageState = { lit: false, mode: 'warm', snowman: { balls: [], parts: 0 } };

const other = (who: Who): Who => (who === 'a' ? 'b' : 'a');

/**
 * 두 사람이 함께 보는 상태를 맞춘다.
 * 장식과 편지는 각자 자기 것만 바꾸고, 마을 상태는 version이 큰 쪽을 따른다.
 */
export class Sync {
  readonly events = new Emitter<SyncEvents>();
  status: LinkStatus = 'searching';
  partner: Profile | null = null;

  private readonly storageKey: string;
  private readonly id = crypto.randomUUID();
  private readonly rank: number;
  private partnerRank = -1;
  private saved: Saved;

  constructor(
    private readonly transport: Transport,
    room: string,
    invitedPartner: boolean,
    public me: Profile,
    private readonly storage: Pick<Storage, 'getItem' | 'setItem'> = localStorage,
  ) {
    // 보통은 초대한 쪽이 크다. 양쪽이 모두 초대한 사람으로 들어와도 난수로 순서가 정해진다.
    this.rank = (invitedPartner ? 1 : 0) + Math.random() * 0.5;
    this.storageKey = `village:${room}`;
    this.saved = this.load();
    transport.events.on('status', (status) => this.onStatus(status));
    transport.events.on('message', (message) => this.onMessage(message));
  }

  /** 두 사람의 의견이 갈릴 때 내가 결정하는지 여부 */
  get host(): boolean {
    return this.rank > this.partnerRank;
  }

  get village(): VillageState {
    return this.saved.village;
  }

  /** 받은 편지. 오래된 것부터 정렬되어 있다. */
  get letters(): readonly Letter[] {
    return this.saved.inbox;
  }

  /** 아직 읽지 않은 첫 번째 편지의 순서. 모두 읽었으면 -1이다. */
  get firstUnread(): number {
    return this.saved.inbox.findIndex(({ at }) => at > this.saved.readAt);
  }

  markRead(letter: Letter): void {
    if (letter.at <= this.saved.readAt) return;
    this.saved.readAt = letter.at;
    this.save();
  }

  /** 두 사람이 단 장식을 합친 목록. 같은 자리에 겹치면 캐릭터 a의 장식을 사용한다. */
  get ornaments(): Ornaments {
    const { mine, theirs } = this.saved;
    return this.me.who === 'a' ? { ...theirs, ...mine } : { ...mine, ...theirs };
  }

  setProfile(change: Partial<Profile>): void {
    this.me = { ...this.me, ...change };
    this.transport.send({ t: 'profile', profile: this.me });
  }

  hang(id: string, value: Ornaments[string]): boolean {
    if (id in this.ornaments) return false;
    this.saved.mine[id] = value;
    this.save();
    this.transport.send({ t: 'ornament', id, value });
    this.events.emit('ornaments', undefined);
    return true;
  }

  /** 내가 단 장식만 뗄 수 있다. */
  takeDown(id: string): boolean {
    if (!(id in this.saved.mine)) return false;
    delete this.saved.mine[id];
    this.save();
    this.transport.send({ t: 'ornament', id, value: null });
    this.events.emit('ornaments', undefined);
    return true;
  }

  writeLetter(text: string): void {
    const letter = { text, at: Date.now() };
    this.saved.outbox = [...this.saved.outbox, letter].slice(-LETTERS_KEPT);
    this.save();
    this.transport.send({ t: 'letter', letter });
  }

  updateVillage(change: Partial<VillageState>): void {
    this.saved.version += 1;
    this.saved.village = { ...this.saved.village, ...change };
    this.save();
    this.transport.send({ t: 'village', version: this.saved.version, village: this.saved.village });
    this.events.emit('village', this.saved.village);
  }

  sendPose(pose: PoseData): void {
    this.transport.send({ t: 'pose', d: pose });
  }

  sendEvent(event: VillageEvent): void {
    this.transport.send({ t: 'event', event });
  }

  close(): void {
    this.transport.close();
  }

  private onStatus(status: LinkStatus): void {
    this.status = status;
    if (status === 'connected') this.sendHello();
    else if (this.partner) {
      this.partnerRank = -1;
      this.partner = null;
      this.events.emit('partner', null);
    }
    this.events.emit('status', status);
  }

  private sendHello(): void {
    const { mine, outbox, version, village } = this.saved;
    this.transport.send({ t: 'hello', id: this.id, rank: this.rank, profile: this.me, ornaments: mine, letters: outbox, version, village });
  }

  private onMessage(message: Message): void {
    switch (message.t) {
      case 'hello':
        this.receiveHello(message);
        break;
      case 'profile':
        this.setPartner(message.profile);
        break;
      case 'pose':
        this.events.emit('pose', message.d);
        break;
      case 'ornament':
        if (message.value) this.saved.theirs[message.id] = message.value;
        else delete this.saved.theirs[message.id];
        this.save();
        this.events.emit('ornaments', undefined);
        break;
      case 'letter':
        this.receiveLetters([message.letter]);
        break;
      case 'village':
        this.receiveVillage(message.version, message.village);
        break;
      case 'event':
        this.events.emit('event', message.event);
        break;
    }
  }

  private receiveHello(message: Extract<Message, { t: 'hello' }>): void {
    this.partnerRank = message.rank;
    // 두 사람이 같은 캐릭터를 고르면 초대받은 쪽이 다른 캐릭터로 바꾼다.
    if (message.profile.who === this.me.who && !this.host) {
      this.setProfile({ who: other(this.me.who) });
      this.events.emit('me', this.me);
    }
    const who = message.profile.who === this.me.who ? other(this.me.who) : message.profile.who;
    this.setPartner({ ...message.profile, who });
    this.saved.theirs = message.ornaments;
    this.receiveVillage(message.version, message.village);
    this.save();
    this.events.emit('ornaments', undefined);
    this.receiveLetters(message.letters);
  }

  private setPartner(profile: Profile): void {
    this.partner = profile;
    this.events.emit('partner', profile);
  }

  /** 이미 받은 편지는 건너뛴다. 여러 통이 한꺼번에 와도 한 번만 알린다. */
  private receiveLetters(letters: Letter[]): void {
    const known = new Set(this.saved.inbox.map(({ at }) => at));
    const fresh = letters.filter(({ at }) => !known.has(at));
    if (fresh.length === 0) return;
    this.saved.inbox = [...this.saved.inbox, ...fresh].sort((a, b) => a.at - b.at).slice(-LETTERS_KEPT);
    this.save();
    this.events.emit('letters', undefined);
  }

  /** 두 사람이 같은 순간에 바꾸면 version이 같아진다. 이때는 결정권이 있는 쪽의 상태로 맞춘다. */
  private receiveVillage(version: number, village: VillageState): void {
    const newer = version > this.saved.version || (version === this.saved.version && !this.host);
    if (!newer) return;
    this.saved.version = version;
    this.saved.village = village;
    this.save();
    this.events.emit('village', village);
  }

  private load(): Saved {
    const blank: Saved = { mine: {}, theirs: {}, version: 0, village: emptyVillage, inbox: [], outbox: [], readAt: 0 };
    try {
      const text = this.storage.getItem(this.storageKey);
      return text ? { ...blank, ...(JSON.parse(text) as Partial<Saved>) } : blank;
    } catch {
      return blank;
    }
  }

  private save(): void {
    try {
      this.storage.setItem(this.storageKey, JSON.stringify(this.saved));
    } catch {
      // 비공개 모드에서는 저장하지 못할 수 있다. 접속해 있는 동안의 상태는 그대로 유지된다.
    }
  }
}
