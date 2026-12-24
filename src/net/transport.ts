import type { Emitter } from '../core/emitter';
import type { LinkStatus, Message } from './messages';

export interface TransportEvents {
  status: LinkStatus;
  message: Message;
}

/** 두 사람 사이에서 메시지를 주고받는 통로 */
export interface Transport {
  readonly events: Emitter<TransportEvents>;
  send(message: Message): void;
  close(): void;
}
