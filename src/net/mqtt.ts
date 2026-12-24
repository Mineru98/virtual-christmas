/** MQTT 3.1.1에서 이 앱에 필요한 부분(QoS 0 발행과 구독)만 다룬다. */

const encoder = new TextEncoder();
const decoder = new TextDecoder();

const text = (value: string): Uint8Array => {
  const bytes = encoder.encode(value);
  return Uint8Array.of(bytes.length >> 8, bytes.length & 255, ...bytes);
};

function packet(header: number, ...parts: Uint8Array[]): Uint8Array<ArrayBuffer> {
  const length = parts.reduce((sum, part) => sum + part.length, 0);
  const size: number[] = [];
  let rest = length;
  do {
    size.push((rest & 127) | (rest > 127 ? 128 : 0));
    rest >>= 7;
  } while (rest > 0);
  const bytes = new Uint8Array(1 + size.length + length);
  bytes[0] = header;
  bytes.set(size, 1);
  let at = 1 + size.length;
  for (const part of parts) {
    bytes.set(part, at);
    at += part.length;
  }
  return bytes;
}

export const connectPacket = (clientId: string, keepAlive: number) =>
  packet(0x10, text('MQTT'), Uint8Array.of(4, 2, keepAlive >> 8, keepAlive & 255), text(clientId));

export const subscribePacket = (topic: string) => packet(0x82, Uint8Array.of(0, 1), text(topic), Uint8Array.of(0));

export const publishPacket = (topic: string, payload: Uint8Array) => packet(0x30, text(topic), payload);

export const pingPacket = () => packet(0xc0);

export type Incoming = { type: 'connected' } | { type: 'refused' } | { type: 'subscribed' } | { type: 'message'; payload: Uint8Array } | { type: 'other' };

/** 여러 조각으로 나뉘어 오거나 한 번에 합쳐져서 오는 데이터를 패킷 단위로 자른다. */
export class PacketReader {
  private buffer = new Uint8Array(0);

  push(chunk: Uint8Array): Incoming[] {
    const joined = new Uint8Array(this.buffer.length + chunk.length);
    joined.set(this.buffer);
    joined.set(chunk, this.buffer.length);
    this.buffer = joined;
    const packets: Incoming[] = [];
    for (;;) {
      let length = 0;
      let shift = 0;
      let at = 1;
      let byte = 128;
      while (byte & 128) {
        if (at >= this.buffer.length) return packets;
        byte = this.buffer[at++];
        length |= (byte & 127) << shift;
        shift += 7;
      }
      if (this.buffer.length < at + length) return packets;
      packets.push(this.parse(this.buffer[0], this.buffer.slice(at, at + length)));
      this.buffer = this.buffer.slice(at + length);
    }
  }

  private parse(header: number, body: Uint8Array): Incoming {
    switch (header >> 4) {
      case 2:
        return { type: body[1] === 0 ? 'connected' : 'refused' };
      case 3: {
        const topicLength = (body[0] << 8) | body[1];
        return { type: 'message', payload: body.slice(2 + topicLength) };
      }
      case 9:
        return { type: 'subscribed' };
      default:
        return { type: 'other' };
    }
  }
}

/** 보내는 사람 말고는 읽을 수 없도록 초대 링크의 암호로 잠근다. */
export class Seal {
  private constructor(
    private readonly key: CryptoKey,
    readonly topic: string,
  ) {}

  static async create(room: string, secret: string): Promise<Seal> {
    const digest = (label: string) => crypto.subtle.digest('SHA-256', encoder.encode(`${label}:${room}:${secret}`));
    const key = await crypto.subtle.importKey('raw', await digest('key'), 'AES-GCM', false, ['encrypt', 'decrypt']);
    const name = [...new Uint8Array(await digest('topic'))].slice(0, 16).map((byte) => byte.toString(16).padStart(2, '0'));
    return new Seal(key, `vc/${name.join('')}`);
  }

  async lock(value: unknown): Promise<Uint8Array> {
    const iv = crypto.getRandomValues(new Uint8Array(12));
    const sealed = await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, this.key, encoder.encode(JSON.stringify(value)));
    const bytes = new Uint8Array(12 + sealed.byteLength);
    bytes.set(iv);
    bytes.set(new Uint8Array(sealed), 12);
    return bytes;
  }

  /** 다른 사람이 보낸 데이터이거나 변조되었으면 null을 돌려준다. */
  async unlock(bytes: Uint8Array): Promise<unknown> {
    try {
      const iv = Uint8Array.from(bytes.subarray(0, 12));
      const opened = await crypto.subtle.decrypt({ name: 'AES-GCM', iv }, this.key, Uint8Array.from(bytes.subarray(12)));
      return JSON.parse(decoder.decode(opened)) as unknown;
    } catch {
      return null;
    }
  }
}
