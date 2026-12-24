import type { Letter } from '../net/messages';
import { h, icon } from './dom';

const LETTER_LIMIT = 600;
const WISH_LIMIT = 24;

interface SheetOptions {
  title: string;
  body: HTMLElement;
  /** 아래쪽 버튼. 없으면 닫기만 표시한다. */
  action?: { label: string; run: () => void };
  onClose: () => void;
}

/** 끈으로 매단 선물 꼬리표 모양의 창 */
function sheet({ title, body, action, onClose }: SheetOptions): HTMLElement {
  const element = h(
    'div',
    { class: 'sheet', attrs: { role: 'dialog', 'aria-modal': 'true', 'aria-label': title } },
    h('div', { class: 'paper' }, h('h2', {}, title), body),
    h(
      'div',
      { class: 'sheet-actions' },
      action && h('button', { type: 'button', class: 'primary', onclick: action.run }, action.label),
      h('button', { type: 'button', class: 'round', onclick: onClose, attrs: { 'aria-label': '닫기' } }, icon('close')),
    ),
  );
  element.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') onClose();
  });
  return element;
}

interface ReaderOptions {
  name: string;
  letters: readonly Letter[];
  /** 처음에 펼칠 편지의 순서 */
  start: number;
  onShow: (letter: Letter) => void;
  onReply: () => void;
  onClose: () => void;
}

/** 받은 편지를 펼친다. 두 통 이상이면 아래쪽에서 앞뒤로 넘긴다. */
export function letterReader({ name, letters, start, onShow, onReply, onClose }: ReaderOptions): HTMLElement {
  const text = h('p', { class: 'handwriting', tabIndex: 0, attrs: { 'aria-live': 'polite' } });
  const count = h('span');
  const turn = (step: number, label: string, name: 'back' | 'next') => h('button', { type: 'button', onclick: () => show(at + step), attrs: { 'aria-label': label } }, icon(name));
  const previous = turn(-1, '이전 편지', 'back');
  const next = turn(1, '다음 편지', 'next');
  let at = start;
  const show = (index: number) => {
    at = index;
    text.textContent = letters[at].text;
    text.scrollTop = 0;
    count.textContent = `${at + 1} / ${letters.length}`;
    previous.disabled = at === 0;
    next.disabled = at === letters.length - 1;
    onShow(letters[at]);
  };
  show(start);
  const body = h('div', { class: 'letter' }, text, letters.length > 1 && h('div', { class: 'pager' }, previous, count, next));
  return sheet({ title: `${name}에게서 온 편지`, body, action: { label: '답장 쓰기', run: onReply }, onClose });
}

/** onClose에는 쓰던 글을 넘겨서 다시 열었을 때 이어 쓸 수 있게 한다. */
export function letterWriter(name: string, draft: string, onSend: (text: string) => void, onClose: (draft: string) => void): HTMLElement {
  const input = h('textarea', { class: 'handwriting', maxLength: LETTER_LIMIT, value: draft, placeholder: '하고 싶은 말을 적어 보세요', attrs: { 'aria-label': '편지 내용' } });
  const send = () => {
    const text = input.value.trim();
    if (text) onSend(text);
    else input.focus();
  };
  return sheet({ title: `${name}에게 쓰는 편지`, body: input, action: { label: '선물 상자에 넣기', run: send }, onClose: () => onClose(input.value) });
}

export function wishWriter(onRelease: (wish: string) => void, onClose: () => void): HTMLElement {
  const input = h('input', { type: 'text', class: 'handwriting wish', maxLength: WISH_LIMIT, enterKeyHint: 'done', placeholder: '소원을 적어 보세요', attrs: { 'aria-label': '소원', autocomplete: 'off' } });
  const release = () => {
    const wish = input.value.trim();
    if (wish) onRelease(wish);
    else input.focus();
  };
  input.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.isComposing) release();
  });
  return sheet({ title: '소원 등불', body: input, action: { label: '등불 띄우기', run: release }, onClose });
}
