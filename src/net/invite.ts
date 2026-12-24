/** 방 번호와 암호. 주소의 # 뒤에만 들어가므로 웹 서버로 전송되지 않는다. */
export interface Invite {
  room: string;
  secret: string;
}

const ALPHABET = 'abcdefghijkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789';

function randomCode(length: number): string {
  const limit = 256 - (256 % ALPHABET.length);
  let code = '';
  while (code.length < length) {
    for (const byte of crypto.getRandomValues(new Uint8Array(length))) {
      if (byte < limit && code.length < length) code += ALPHABET[byte % ALPHABET.length];
    }
  }
  return code;
}

export function createInvite(): Invite {
  return { room: randomCode(10), secret: randomCode(20) };
}

export function parseInvite(hash: string): Invite | null {
  const match = /^#?([A-Za-z0-9]{10})\.([A-Za-z0-9]{20})$/.exec(hash);
  return match ? { room: match[1], secret: match[2] } : null;
}

export function inviteUrl(invite: Invite, page: string = location.href): string {
  const url = new URL(page);
  url.search = '';
  url.hash = `${invite.room}.${invite.secret}`;
  return url.href;
}
