import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { Emitter } from '../src/core/emitter';
import { combine } from '../src/net/link';
import type { LinkStatus, Message } from '../src/net/messages';
import { connectPacket, PacketReader, publishPacket, Seal, subscribePacket } from '../src/net/mqtt';
import type { Transport, TransportEvents } from '../src/net/transport';

describe('MQTT 패킷', () => {
  it('규격에 맞는 접속과 구독 패킷을 만든다', () => {
    expect([...connectPacket('ab', 40)]).toEqual([0x10, 14, 0, 4, 77, 81, 84, 84, 4, 2, 0, 40, 0, 2, 97, 98]);
    expect([...subscribePacket('a/b')]).toEqual([0x82, 8, 0, 1, 0, 3, 97, 47, 98, 0]);
  });

  it('조각나거나 합쳐진 데이터를 패킷 단위로 읽는다', () => {
    const payload = new Uint8Array(300).map((_, i) => i % 251);
    const stream = new Uint8Array([0x20, 2, 0, 0, 0x90, 3, 0, 1, 0, ...publishPacket('t', payload), ...publishPacket('t', Uint8Array.of(7))]);
    const reader = new PacketReader();
    const packets = [];
    for (let at = 0; at < stream.length; at += 37) packets.push(...reader.push(stream.slice(at, at + 37)));
    expect(packets.map((packet) => packet.type)).toEqual(['connected', 'subscribed', 'message', 'message']);
    expect(packets[2]).toEqual({ type: 'message', payload });
  });
});

describe('암호화', () => {
  it('같은 초대 링크로만 열 수 있다', async () => {
    const mine = await Seal.create('room', 'secret');
    const same = await Seal.create('room', 'secret');
    const stranger = await Seal.create('room', 'other');
    const sealed = await mine.lock({ hello: '메리 크리스마스' });
    expect(new TextDecoder().decode(sealed)).not.toContain('크리스마스');
    expect(await same.unlock(sealed)).toEqual({ hello: '메리 크리스마스' });
    expect(await stranger.unlock(sealed)).toBeNull();
    expect(same.topic).toBe(mine.topic);
    expect(stranger.topic).not.toBe(mine.topic);
  });
});

describe('통로 선택', () => {
  beforeEach(() => void vi.useFakeTimers());
  afterEach(() => void vi.useRealTimers());

  const fake = () => {
    const events = new Emitter<TransportEvents>();
    const sent: Message[] = [];
    const transport: Transport = { events, send: (message) => sent.push(message), close: () => {} };
    return { transport, sent, set: (status: LinkStatus) => events.emit('status', status), get: (message: Message) => events.emit('message', message) };
  };
  const pose: Message = { t: 'pose', d: [0, 0, 0, 0, 0, 0] };
  const hello = (id: string): Message => ({ t: 'hello', id, rank: 1, profile: { name: id, who: 'a', away: false }, ornaments: {}, letters: [], version: 0, village: { lit: false, mode: 'warm', snowman: { balls: [], parts: 0 } } });

  const setup = () => {
    const direct = fake();
    const relay = fake();
    const link = combine([direct.transport, relay.transport], 7000);
    const seen: LinkStatus[] = [];
    link.events.on('status', (status) => seen.push(status));
    return { direct, relay, link, seen };
  };

  it('직접 연결이 되면 바로 쓴다', () => {
    const { direct, link, seen } = setup();
    direct.set('connected');
    link.send(pose);
    expect(seen).toEqual(['connected']);
    expect(direct.sent).toHaveLength(1);
  });

  it('직접 연결이 안 되면 기다린 뒤 우회로를 쓴다', () => {
    const { relay, link, seen } = setup();
    relay.set('connected');
    vi.advanceTimersByTime(6900);
    expect(seen).toEqual([]);
    vi.advanceTimersByTime(200);
    link.send(pose);
    expect(seen).toEqual(['connected']);
    expect(relay.sent).toHaveLength(1);
  });

  it('우회로를 쓰다가 직접 연결이 되면 옮기고 상태를 다시 맞추게 한다', () => {
    const { direct, relay, link, seen } = setup();
    relay.set('connected');
    vi.advanceTimersByTime(7100);
    direct.set('connected');
    link.send(pose);
    expect(seen).toEqual(['connected', 'connected']);
    expect(direct.sent).toHaveLength(1);
  });

  it('직접 연결이 끊기면 기다리지 않고 우회로로 넘어간다', () => {
    const { direct, relay, link, seen } = setup();
    direct.set('connected');
    relay.set('connected');
    direct.set('searching');
    link.send(pose);
    expect(seen).toEqual(['connected', 'connected']);
    expect(relay.sent).toHaveLength(1);
  });

  it('상대가 우회로로 먼저 인사하면 같은 통로로 답한다', () => {
    const { relay, link, seen } = setup();
    relay.set('connected');
    const received = vi.fn();
    link.events.on('message', received);
    relay.get(hello('가'));
    expect(seen).toEqual(['connected']);
    expect(received).toHaveBeenCalledOnce();
  });

  it('다른 통로에 연결된 세 번째 창의 메시지는 전달하지 않는다', () => {
    const { direct, relay, link } = setup();
    const received = vi.fn();
    link.events.on('message', received);
    direct.set('connected');
    direct.get(hello('상대'));
    relay.set('connected');
    relay.get(hello('세 번째 창'));
    relay.get(pose);
    expect(received).toHaveBeenCalledOnce();
    direct.get(pose);
    expect(received).toHaveBeenCalledTimes(2);
  });

  it('통로를 옮기는 동안에는 같은 상대의 메시지를 양쪽에서 받는다', () => {
    const { direct, relay, link } = setup();
    const received = vi.fn();
    link.events.on('message', received);
    relay.set('connected');
    relay.get(hello('상대'));
    direct.set('connected');
    direct.get(hello('상대'));
    relay.get(pose);
    expect(received).toHaveBeenCalledTimes(3);
  });

  it('지금 통로의 상대를 아직 모르면 다른 통로로 온 인사도 받는다', () => {
    const { direct, relay, link } = setup();
    const received = vi.fn();
    link.events.on('message', received);
    relay.set('connected');
    vi.advanceTimersByTime(7100);
    direct.get(hello('상대'));
    expect(received).toHaveBeenCalledOnce();
  });

  it('모든 통로가 서버에 접속하지 못할 때만 인터넷이 끊겼다고 알린다', () => {
    const { direct, relay, seen } = setup();
    direct.set('offline');
    expect(seen).toEqual([]);
    relay.set('offline');
    expect(seen).toEqual(['offline']);
    relay.set('searching');
    expect(seen).toEqual(['offline', 'searching']);
  });

  it('모든 통로가 끊기면 다시 찾는 상태가 된다', () => {
    const { direct, seen } = setup();
    direct.set('connected');
    direct.set('searching');
    expect(seen).toEqual(['connected', 'searching']);
  });
});
