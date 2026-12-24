import { Emitter } from '../core/emitter';
import type { Invite } from './invite';
import type { LinkStatus, Message } from './messages';
import { connectPacket, PacketReader, pingPacket, publishPacket, Seal, subscribePacket } from './mqtt';
import type { Transport, TransportEvents } from './transport';

const KEEP_ALIVE_S = 40;
const BEACON_MS = 2500;
const LOST_MS = 9000;
const RETRY_MS = 5000;
/** 내가 보낸 신호도 서버가 되돌려주므로, 이만큼 조용하면 끊어진 연결이다. */
const SILENT_MS = 12000;
const POSE_GAP_MS = 150;

/** from은 보낸 쪽, to는 짝으로 정한 상대. m이 없으면 접속해 있다는 신호이다. */
interface Envelope {
  from: string;
  to: string | null;
  m?: Message;
  bye?: true;
}

const isEnvelope = (value: unknown): value is Envelope => typeof value === 'object' && value !== null && typeof (value as Envelope).from === 'string';

/**
 * 통신망이 직접 연결을 막을 때 쓰는 우회로.
 * 공개 MQTT 서버를 거치지만, 내용은 초대 링크의 암호로 잠겨 있어서 서버가 읽을 수 없다.
 */
export function openRelay(invite: Invite, url: string): Transport {
  const events = new Emitter<TransportEvents>();
  const me = crypto.randomUUID().slice(0, 12);
  const strangers = new Map<string, string>();
  let status: LinkStatus = 'searching';
  let socket: WebSocket | null = null;
  let seal: Seal | null = null;
  let ready = false;
  let closed = false;
  let partner: string | null = null;
  let seenAt = 0;
  let heardAt = 0;
  let retry = 0;
  let lastPose = 0;
  let outgoing: Promise<void> = Promise.resolve();
  let incoming: Promise<void> = Promise.resolve();

  const setStatus = (next: LinkStatus) => {
    if (next === status) return;
    status = next;
    events.emit('status', next);
  };

  const losePartner = () => {
    partner = null;
    setStatus(ready ? 'searching' : 'offline');
  };

  // 암호화는 비동기이므로 한 줄로 이어서 보낸 순서를 지킨다.
  const post = (content: Pick<Envelope, 'm' | 'bye'>) => {
    outgoing = outgoing.then(async () => {
      if (!seal || !ready || socket?.readyState !== WebSocket.OPEN) return;
      const envelope: Envelope = { from: me, to: partner, ...content };
      socket.send(publishPacket(seal.topic, await seal.lock(envelope)));
    });
  };

  const receive = (envelope: Envelope) => {
    if (envelope.from === me) return;
    if (envelope.bye) {
      strangers.delete(envelope.from);
      if (envelope.from === partner) losePartner();
      return;
    }
    if (partner === null && (envelope.to === null || envelope.to === me)) {
      partner = envelope.from;
      seenAt = Date.now();
      post({});
      setStatus('connected');
    }
    if (envelope.from !== partner) {
      if (envelope.to) strangers.set(envelope.from, envelope.to);
      // 다른 두 사람이 이미 서로 짝이면 방이 찬 것이다.
      if (partner === null && [...strangers].some(([from, to]) => strangers.get(to) === from)) setStatus('full');
      return;
    }
    seenAt = Date.now();
    if (envelope.m && envelope.to === me) events.emit('message', envelope.m);
  };

  const open = () => {
    window.clearTimeout(retry);
    if (closed || !seal) return;
    const current = new WebSocket(url, 'mqtt');
    const reader = new PacketReader();
    const { topic } = seal;
    current.binaryType = 'arraybuffer';
    socket = current;
    ready = false;
    heardAt = Date.now();
    current.onopen = () => current.send(connectPacket(`vc-${me}`, KEEP_ALIVE_S));
    current.onmessage = ({ data }: MessageEvent<ArrayBuffer>) => {
      heardAt = Date.now();
      for (const packet of reader.push(new Uint8Array(data))) {
        if (packet.type === 'connected') current.send(subscribePacket(topic));
        else if (packet.type === 'refused') current.close();
        else if (packet.type === 'subscribed') {
          ready = true;
          if (status === 'offline') setStatus('searching');
          post({});
        } else if (packet.type === 'message') {
          incoming = incoming.then(async () => {
            const envelope = await seal?.unlock(packet.payload);
            if (!closed && isEnvelope(envelope)) receive(envelope);
          });
        }
      }
    };
    current.onclose = () => {
      if (current !== socket) return;
      ready = false;
      if (partner === null) setStatus('offline');
      if (!closed) retry = window.setTimeout(open, RETRY_MS);
    };
  };

  /** 다른 앱에 다녀오면 끊어진 소켓이 열린 것처럼 남아 있을 수 있다. 응답이 없으면 버리고 새로 연결한다. */
  const revive = () => {
    if (socket && socket.readyState <= WebSocket.OPEN && Date.now() - heardAt < SILENT_MS) return;
    const old = socket;
    socket = null;
    old?.close();
    open();
  };
  const onVisible = () => {
    if (!document.hidden) revive();
  };
  document.addEventListener('visibilitychange', onVisible);
  window.addEventListener('online', revive);

  void Seal.create(invite.room, invite.secret).then((created) => {
    seal = created;
    open();
  });
  const beacon = window.setInterval(() => {
    if (partner && Date.now() - seenAt > LOST_MS) losePartner();
    if (Date.now() - heardAt > SILENT_MS) revive();
    post({});
  }, BEACON_MS);
  const ping = window.setInterval(() => {
    if (ready) socket?.send(pingPacket());
  }, (KEEP_ALIVE_S * 1000) / 2);

  return {
    events,
    send(message) {
      if (status !== 'connected') return;
      if (message.t === 'pose') {
        const now = Date.now();
        if (now - lastPose < POSE_GAP_MS) return;
        lastPose = now;
      }
      post({ m: message });
    },
    close() {
      post({ bye: true });
      outgoing = outgoing.then(() => {
        closed = true;
        socket?.close();
      });
      window.clearInterval(beacon);
      window.clearInterval(ping);
      document.removeEventListener('visibilitychange', onVisible);
      window.removeEventListener('online', revive);
    },
  };
}
