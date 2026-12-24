import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { LinkStatus, Message } from '../src/net/messages';
import { openRelay } from '../src/net/relay';
import type { Transport } from '../src/net/transport';

// 가짜 시간은 바로 지나가지만 암호화에는 실제 시간이 걸려서, 느린 컴퓨터에서는 결과가 달라진다.
// 그래서 여기에서는 잠그지 않고 보낸다. 암호화는 link.test.ts에서 따로 확인한다.
vi.mock('../src/net/mqtt', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../src/net/mqtt')>()),
  Seal: {
    create: async () => ({
      topic: 'vc/test',
      lock: async (value: unknown) => new TextEncoder().encode(JSON.stringify(value)),
      unlock: async (bytes: Uint8Array) => JSON.parse(new TextDecoder().decode(bytes)) as unknown,
    }),
  },
}));

const invite = { room: 'room123456', secret: 'secret' };
const pose: Message = { t: 'pose', d: [1, 2, 0, 0, 0, 0] };

/** 받은 메시지를 구독자 모두에게 돌려주는 가짜 MQTT 서버 */
class FakeSocket {
  static readonly OPEN = 1;
  static all: FakeSocket[] = [];
  static down = false;
  readyState = 0;
  frozen = false;
  binaryType = '';
  onopen: () => void = () => {};
  onmessage: (event: { data: ArrayBuffer }) => void = () => {};
  onclose: () => void = () => {};

  constructor() {
    FakeSocket.all.push(this);
    setTimeout(() => {
      if (FakeSocket.down) {
        this.close();
        return;
      }
      this.readyState = 1;
      this.onopen();
    }, 10);
  }

  send(packet: Uint8Array): void {
    if (this.frozen) return;
    const reply = (...bytes: number[]) => this.receive(Uint8Array.from(bytes));
    const type = packet[0] >> 4;
    if (type === 1) reply(0x20, 2, 0, 0);
    if (type === 8) reply(0x90, 3, 0, 1, 0);
    if (type === 3) for (const socket of FakeSocket.all) if (socket.readyState === 1 && !socket.frozen) socket.receive(packet);
  }

  private receive(bytes: Uint8Array): void {
    this.onmessage({ data: Uint8Array.from(bytes).buffer });
  }

  close(): void {
    this.readyState = 3;
    // 멈춘 소켓은 닫아 달라고 해도 알림이 오지 않을 수 있다.
    if (!this.frozen) this.onclose();
  }
}

describe('우회 연결', () => {
  const opened: Transport[] = [];
  let page: { hidden: boolean; listeners: Set<() => void> };

  const join = () => {
    const transport = openRelay(invite, 'wss://example.com');
    const seen: LinkStatus[] = [];
    const received: Message[] = [];
    transport.events.on('status', (status) => seen.push(status));
    transport.events.on('message', (message) => received.push(message));
    opened.push(transport);
    return { transport, seen, received };
  };
  const pass = (ms: number) => vi.advanceTimersByTimeAsync(ms);

  beforeEach(() => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'Date'] });
    FakeSocket.all = [];
    FakeSocket.down = false;
    page = { hidden: false, listeners: new Set() };
    vi.stubGlobal('WebSocket', FakeSocket);
    vi.stubGlobal('window', Object.assign(globalThis, { addEventListener: () => {}, removeEventListener: () => {} }));
    vi.stubGlobal('document', {
      get hidden() {
        return page.hidden;
      },
      addEventListener: (_: string, listener: () => void) => page.listeners.add(listener),
      removeEventListener: (_: string, listener: () => void) => page.listeners.delete(listener),
    });
  });

  afterEach(() => {
    opened.splice(0).forEach((transport) => transport.close());
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it('두 사람이 서로를 찾아서 메시지를 주고받는다', async () => {
    const a = join();
    const b = join();
    await pass(4000);
    expect(a.seen).toEqual(['connected']);
    expect(b.seen).toEqual(['connected']);
    a.transport.send(pose);
    await pass(500);
    expect(b.received).toEqual([pose]);
  });

  it('응답이 없는 소켓을 알아채고 스스로 다시 연결한다', async () => {
    const a = join();
    const b = join();
    await pass(4000);
    FakeSocket.all[0].frozen = true;
    await pass(24000);
    expect(b.seen).toEqual(['connected', 'searching', 'connected']);
    expect(a.seen.at(-1)).toBe('connected');
    a.transport.send(pose);
    await pass(500);
    expect(b.received).toEqual([pose]);
  });

  it('서버에 접속하지 못하면 알리고, 다시 접속하면 상대를 찾는 상태로 돌아간다', async () => {
    FakeSocket.down = true;
    const { seen } = join();
    await pass(1000);
    expect(seen).toEqual(['offline']);
    FakeSocket.down = false;
    await pass(6000);
    expect(seen).toEqual(['offline', 'searching']);
  });

  it('다른 앱에 다녀오면 기다리지 않고 바로 다시 연결한다', async () => {
    join();
    await pass(4000);
    page.hidden = true;
    FakeSocket.all[0].frozen = true;
    // 휴대폰이 웹페이지를 멈추면 시간만 흐르고 타이머는 실행되지 않는다.
    vi.setSystemTime(Date.now() + 60000);
    page.hidden = false;
    page.listeners.forEach((listener) => listener());
    expect(FakeSocket.all).toHaveLength(2);
  });

  it('정상으로 연결되어 있으면 소켓을 새로 만들지 않는다', async () => {
    join();
    join();
    await pass(30000);
    page.listeners.forEach((listener) => listener());
    await pass(1000);
    expect(FakeSocket.all).toHaveLength(2);
  });
});
