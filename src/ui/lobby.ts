import type { Who } from '../net/messages';
import { h } from './dom';

export interface LobbyOptions {
  /** 초대 링크로 들어온 경우 true */
  invited: boolean;
  name: string;
  who: Who;
  onPick: (who: Who) => void;
  onEnter: (name: string) => void;
}

const NAME_LIMIT = 12;

/** 이름을 입력하고, 장면 속 캐릭터를 눌러 고르는 화면 */
export class LobbyView {
  readonly element: HTMLElement;
  private readonly picks: Record<Who, HTMLLabelElement>;
  private readonly submit: HTMLButtonElement;
  private readonly enterLabel: string;

  constructor(options: LobbyOptions) {
    this.enterLabel = options.invited ? '들어가기' : '초대하기';
    const pick = (who: Who, text: string) =>
      h(
        'label',
        { class: 'pick' },
        h('input', { type: 'radio', name: 'who', value: who, class: 'visually-hidden', checked: options.who === who, onchange: () => options.onPick(who) }),
        text,
      );
    this.picks = { a: pick('a', '남자'), b: pick('b', '여자') };
    const input = h('input', {
      type: 'text',
      name: 'nickname',
      value: options.name,
      maxLength: NAME_LIMIT,
      enterKeyHint: 'go',
      placeholder: '상대에게 보일 이름',
      required: true,
      attrs: { autocomplete: 'nickname' },
    });
    this.submit = h('button', { type: 'submit', class: 'primary', disabled: true }, '불러오는 중');
    this.element = h(
      'form',
      {
        class: 'lobby',
        onsubmit: (event: SubmitEvent) => {
          event.preventDefault();
          const name = input.value.trim();
          if (!name) {
            input.focus();
            return;
          }
          input.blur();
          options.onEnter(name);
        },
      },
      h('h1', {}, '둘만의 크리스마스 마을'),
      h('fieldset', {}, h('legend', { class: 'visually-hidden' }, '내 캐릭터'), this.picks.a, this.picks.b),
      h('div', { class: 'enter' }, h('label', { class: 'field' }, h('span', { attrs: { style: 'flex: none' } }, '이름'), input), this.submit),
    );
  }

  /** 1이 되면 입장 버튼을 누를 수 있다. */
  set progress(ratio: number) {
    const ready = ratio >= 1;
    this.submit.disabled = !ready;
    this.submit.textContent = ready ? this.enterLabel : `불러오는 중 ${Math.round(ratio * 100)}%`;
  }

  choose(who: Who): void {
    (this.picks[who].firstElementChild as HTMLInputElement).checked = true;
  }

  /** 캐릭터 발밑에 이름표를 맞춘다. */
  movePick(who: Who, x: number, y: number): void {
    this.picks[who].style.transform = `translate(${x}px, ${y}px) translate(-50%, 0)`;
  }
}
