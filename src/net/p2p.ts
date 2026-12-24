import { joinRoom } from 'trystero';
import { Emitter } from '../core/emitter';
import type { Invite } from './invite';
import type { LinkStatus, Message } from './messages';
import type { Transport, TransportEvents } from './transport';

const APP_ID = 'mineru98.github.io/virtual-christmas';

/** 두 휴대폰을 WebRTC로 직접 연결한다. 서버에는 연결에 필요한 암호화된 신호만 전달된다. */
export function openP2P(invite: Invite): Transport {
  const events = new Emitter<TransportEvents>();
  const room = joinRoom({ appId: APP_ID, password: invite.secret, maxUsers: 2, identity: 'none' }, invite.room);
  const action = room.makeAction<Message>('m');
  let status: LinkStatus = 'searching';

  const setStatus = (next: LinkStatus) => {
    if (next === status) return;
    status = next;
    events.emit('status', next);
  };

  room.onUserJoin(() => setStatus('connected'), { replay: true });
  room.onUserLeave(() => setStatus('searching'));
  room.onError((error) => {
    if (Object.keys(room.getPeers()).length > 0) return;
    if (error.code === 'room-full') setStatus('full');
    else if (error.code === 'peer-connect-failed') setStatus('blocked');
    else if (error.code === 'relay-failed') setStatus('offline');
  });
  action.onMessage((message) => events.emit('message', message));
  // 인터넷이 돌아온 것은 따로 알려 주지 않으므로 직접 확인한다.
  const onOnline = () => {
    if (status === 'offline') setStatus('searching');
  };
  window.addEventListener('online', onOnline);

  return {
    events,
    send(message) {
      if (status !== 'connected') return;
      action.send(message).catch((error: unknown) => console.warn('메시지를 보내지 못했습니다', error));
    },
    close() {
      window.removeEventListener('online', onOnline);
      void room.leave();
    },
  };
}
