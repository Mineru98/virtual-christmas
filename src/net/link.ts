import { Emitter } from '../core/emitter';
import type { Invite } from './invite';
import type { LinkStatus } from './messages';
import { openP2P } from './p2p';
import { openRelay } from './relay';
import type { Transport, TransportEvents } from './transport';

const RELAYS = ['wss://broker.emqx.io:8084/mqtt', 'wss://broker.hivemq.com:8884/mqtt'];

/** 연결된 통로가 없을 때 앞에 있는 상태부터 알린다. 그래서 모든 통로가 서버에 접속하지 못했을 때만 offline이 된다. */
const UNLINKED: LinkStatus[] = ['full', 'blocked', 'searching', 'offline'];

/** 우회로로 상대를 찾았어도 직접 연결이 될 때까지 이만큼 기다린다. */
const DIRECT_GRACE_MS = 7000;

/**
 * 앞에 있는 통로일수록 우선해서 쓴다. 첫 번째는 직접 연결이고 나머지는 우회로이다.
 * 통로가 바뀌면 connected를 다시 알려서 빠진 내용을 새로 맞추게 한다.
 */
export function combine(routes: Transport[], grace = DIRECT_GRACE_MS): Transport {
  const events = new Emitter<TransportEvents>();
  const statuses: LinkStatus[] = routes.map(() => 'searching');
  /** 통로마다 연결된 상대의 창 번호. 같은 링크를 연 창이 셋 이상이면 통로마다 다를 수 있다. */
  const peers: (string | null)[] = routes.map(() => null);
  let current: number | null = null;
  let reported: LinkStatus = 'searching';
  let waiting: ReturnType<typeof setTimeout> | null = null;

  const report = (status: LinkStatus, force = false) => {
    if (status === reported && !force) return;
    reported = status;
    events.emit('status', status);
  };

  const choose = (patient: boolean) => {
    const best = statuses.indexOf('connected');
    if (best === -1) {
      current = null;
      report(UNLINKED.find((status) => statuses.includes(status)) ?? 'searching');
      return;
    }
    if (best > 0 && current === null && patient) {
      waiting ??= setTimeout(() => {
        waiting = null;
        choose(false);
      }, grace);
      return;
    }
    if (best === current) return;
    current = best;
    report('connected', true);
  };

  routes.forEach((route, index) => {
    route.events.on('status', (status) => {
      statuses[index] = status;
      if (status !== 'connected') peers[index] = null;
      choose(true);
    });
    route.events.on('message', (message) => {
      if (message.t === 'hello') {
        peers[index] = message.id;
        // 상대가 먼저 통로를 정하고 인사했으면 기다리지 않고 같은 통로를 쓴다.
        if (current === null) choose(false);
      }
      if (current === null) return;
      // 통로를 옮기는 동안에는 두 통로로 메시지가 올 수 있다. 지금 상대와 다른 창에서 온 것만 거른다.
      const stranger = peers[current] !== null && peers[index] !== peers[current];
      if (index === current || !stranger) events.emit('message', message);
    });
  });

  return {
    events,
    send(message) {
      if (current !== null) routes[current].send(message);
    },
    close() {
      if (waiting) clearTimeout(waiting);
      for (const route of routes) route.close();
    },
  };
}

export function openLink(invite: Invite): Transport {
  const relays = RELAYS.map((url) => openRelay(invite, url));
  // 개발 서버에서 ?relay=1을 붙이면 우회로만 시험할 수 있다.
  if (import.meta.env.DEV && new URLSearchParams(location.search).has('relay')) return combine(relays, 0);
  return combine([openP2P(invite), ...relays]);
}
