import { describe, expect, it, vi } from 'vitest';
import { Emitter } from '../src/core/emitter';
import { createInvite, inviteUrl, parseInvite } from '../src/net/invite';
import type { LinkStatus, Message, Profile } from '../src/net/messages';
import { Sync } from '../src/net/sync';
import type { Transport, TransportEvents } from '../src/net/transport';

class MemoryStorage {
  readonly data = new Map<string, string>();
  getItem(key: string): string | null {
    return this.data.get(key) ?? null;
  }
  setItem(key: string, value: string): void {
    this.data.set(key, value);
  }
}

/** 두 통로를 메모리에서 연결한다. 메시지는 실제 통신처럼 JSON으로 바꿔 전달한다. */
function pair() {
  const make = () => {
    const events = new Emitter<TransportEvents>();
    let online = false;
    let peer: { events: Emitter<TransportEvents> } | null = null;
    const transport: Transport = {
      events,
      send: (message: Message) => {
        if (online) peer?.events.emit('message', JSON.parse(JSON.stringify(message)) as Message);
      },
      close: () => {},
    };
    return {
      transport,
      link: (other: { events: Emitter<TransportEvents> }) => (peer = other),
      status: (status: LinkStatus) => {
        online = status === 'connected';
        events.emit('status', status);
      },
    };
  };
  const left = make();
  const right = make();
  left.link(right.transport);
  right.link(left.transport);
  return {
    left: left.transport,
    right: right.transport,
    connect() {
      // 두 쪽이 모두 연결된 뒤에 인사를 주고받는 상황을 만든다.
      const queue: (() => void)[] = [];
      for (const side of [left.transport, right.transport]) {
        const { send } = side;
        side.send = (message) => queue.push(() => send(message));
      }
      left.status('connected');
      right.status('connected');
      while (queue.length) queue.shift()?.();
      const flush = (side: Transport) => {
        const { send } = side;
        side.send = (message) => {
          send(message);
          while (queue.length) queue.shift()?.();
        };
      };
      flush(left.transport);
      flush(right.transport);
    },
    disconnect() {
      left.status('searching');
      right.status('searching');
    },
  };
}

const profile = (name: string, who: Profile['who']): Profile => ({ name, who, away: false });

function start(hostWho: Profile['who'] = 'a', guestWho: Profile['who'] = 'b') {
  const link = pair();
  const stores = [new MemoryStorage(), new MemoryStorage()] as const;
  const host = new Sync(link.left, 'room', true, profile('가', hostWho), stores[0]);
  const guest = new Sync(link.right, 'room', false, profile('나', guestWho), stores[1]);
  return { link, host, guest, stores };
}

describe('초대 링크', () => {
  it('만든 주소에서 방 번호와 암호를 다시 읽는다', () => {
    const invite = createInvite();
    const url = inviteUrl(invite, 'https://example.com/village/?q=1#old');
    expect(url.startsWith('https://example.com/village/#')).toBe(true);
    expect(parseInvite(new URL(url).hash)).toEqual(invite);
  });

  it('형식이 다른 주소는 무시한다', () => {
    expect(parseInvite('')).toBeNull();
    expect(parseInvite('#abc')).toBeNull();
    expect(parseInvite('#abcdefghij.<script>')).toBeNull();
  });
});

describe('상태 동기화', () => {
  it('연결되면 서로의 이름과 이미 달아 둔 장식을 받는다', () => {
    const { link, host, guest } = start();
    host.hang('3', ['bauble', 0]);
    guest.hang('7', ['bell', 2]);
    link.connect();
    expect(host.partner?.name).toBe('나');
    expect(guest.partner?.name).toBe('가');
    expect(host.ornaments).toEqual({ 3: ['bauble', 0], 7: ['bell', 2] });
    expect(guest.ornaments).toEqual(host.ornaments);
  });

  it('같은 캐릭터를 고르면 초대받은 쪽이 바뀐다', () => {
    const { link, host, guest } = start('a', 'a');
    const changed = vi.fn();
    guest.events.on('me', changed);
    link.connect();
    expect(host.me.who).toBe('a');
    expect(guest.me.who).toBe('b');
    expect(host.partner?.who).toBe('b');
    expect(guest.partner?.who).toBe('a');
    expect(changed).toHaveBeenCalledOnce();
  });

  it('양쪽 모두 초대한 사람으로 들어와도 캐릭터가 겹치지 않는다', () => {
    const link = pair();
    const left = new Sync(link.left, 'room', true, profile('가', 'a'), new MemoryStorage());
    const right = new Sync(link.right, 'room', true, profile('나', 'a'), new MemoryStorage());
    link.connect();
    expect(new Set([left.me.who, right.me.who]).size).toBe(2);
    expect(left.partner?.who).toBe(right.me.who);
    expect(right.partner?.who).toBe(left.me.who);
    expect(left.host).not.toBe(right.host);
  });

  it('이미 장식이 있는 자리에는 달 수 없고, 내 장식만 뗄 수 있다', () => {
    const { link, host, guest } = start();
    link.connect();
    expect(host.hang('5', ['snowflake', 1])).toBe(true);
    expect(guest.hang('5', ['bell', 0])).toBe(false);
    expect(guest.takeDown('5')).toBe(false);
    expect(host.takeDown('5')).toBe(true);
    expect(guest.ornaments).toEqual({});
  });

  it('끊긴 동안 양쪽이 같은 자리에 달아도 다시 연결되면 결과가 같다', () => {
    const { link, host, guest } = start();
    host.hang('1', ['bauble', 0]);
    guest.hang('1', ['bell', 3]);
    link.connect();
    expect(host.ornaments).toEqual(guest.ornaments);
    expect(host.ornaments['1']).toEqual(['bauble', 0]);
  });

  it('마을 상태는 나중에 바뀐 쪽을 따른다', () => {
    const { link, host, guest } = start();
    guest.updateVillage({ lit: true });
    guest.updateVillage({ mode: 'color' });
    host.updateVillage({ mode: 'twinkle' });
    link.connect();
    expect(host.village).toMatchObject({ lit: true, mode: 'color' });
    expect(guest.village).toEqual(host.village);
    host.updateVillage({ lit: false });
    expect(guest.village.lit).toBe(false);
  });

  it('두 사람이 같은 순간에 바꾸어도 양쪽의 마을 상태가 같아진다', () => {
    const { link, host, guest } = start();
    link.connect();
    const waiting: (() => void)[] = [];
    for (const side of [link.left, link.right]) {
      const { send } = side;
      side.send = (message) => waiting.push(() => send(message));
    }
    host.updateVillage({ mode: 'color' });
    guest.updateVillage({ mode: 'twinkle' });
    waiting.forEach((deliver) => deliver());
    expect(guest.village).toEqual(host.village);
    expect(host.village.mode).toBe('color');
  });

  it('편지는 한 번만 알리고, 상대가 없을 때 쓴 편지도 나중에 전달한다', () => {
    const { link, host, guest } = start();
    const received = vi.fn();
    guest.events.on('letters', received);
    host.writeLetter('메리 크리스마스');
    link.connect();
    link.disconnect();
    link.connect();
    expect(guest.letters.map(({ text }) => text)).toEqual(['메리 크리스마스']);
    expect(received).toHaveBeenCalledOnce();
  });

  it('읽기 전에 편지가 더 와도 모두 남아 있고, 읽은 곳을 새로고침 뒤에도 기억한다', () => {
    vi.useFakeTimers();
    const { link, host, guest, stores } = start();
    link.connect();
    for (const text of ['첫 번째', '두 번째', '세 번째']) {
      vi.advanceTimersByTime(1000);
      host.writeLetter(text);
    }
    vi.useRealTimers();
    expect(guest.letters.map(({ text }) => text)).toEqual(['첫 번째', '두 번째', '세 번째']);
    expect(guest.firstUnread).toBe(0);
    guest.markRead(guest.letters[1]);
    expect(guest.firstUnread).toBe(2);
    const again = new Sync(pair().right, 'room', false, profile('나', 'b'), stores[1]);
    expect(again.firstUnread).toBe(2);
    again.markRead(again.letters[2]);
    expect(again.firstUnread).toBe(-1);
  });

  it('새로고침해도 저장된 상태를 복원한다', () => {
    const { host, stores } = start();
    host.hang('2', ['bauble', 1]);
    host.updateVillage({ lit: true });
    const again = new Sync(pair().left, 'room', true, profile('가', 'a'), stores[0]);
    expect(again.ornaments).toEqual({ 2: ['bauble', 1] });
    expect(again.village.lit).toBe(true);
  });
});
