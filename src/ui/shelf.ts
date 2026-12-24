import type { OrnamentKind } from '../net/messages';
import { h, icon, prefersReducedMotion } from './dom';

export interface ShelfItem {
  kind: OrnamentKind;
  color: number;
  label: string;
  image: HTMLCanvasElement;
}

/** 나무 선반에서 장식을 고르는 화면. 고른 뒤 가지를 누르면 그 자리에 달린다. */
export class ShelfView {
  readonly element: HTMLElement;
  private readonly buttons: HTMLButtonElement[];
  private index = 0;

  constructor(
    private readonly items: ShelfItem[],
    onLeave: () => void,
    /** 고른 장식을 키보드로 한 번 더 눌렀을 때 */
    onRepeat: () => void,
  ) {
    this.buttons = items.map((item, i) =>
      h(
        'button',
        {
          type: 'button',
          // 키보드로 누르면 detail이 0이다.
          onclick: ({ detail }) => (detail === 0 && i === this.index ? onRepeat() : this.select(i)),
          attrs: { 'aria-label': item.label, 'aria-pressed': 'false' },
        },
        item.image,
      ),
    );
    this.element = h(
      'div',
      { class: 'decorate' },
      h('button', { type: 'button', class: 'round leave', onclick: onLeave, attrs: { 'aria-label': '마을로 돌아가기' } }, icon('back')),
      h('div', { class: 'shelf' }, h('ul', { attrs: { 'aria-label': '장식 고르기. 고른 장식을 한 번 더 누르면 화면 가운데의 가지에 달립니다.' } }, ...this.buttons.map((button) => h('li', {}, button)))),
    );
  }

  get selected(): ShelfItem {
    return this.items[this.index];
  }

  select(index: number): void {
    this.index = index;
    this.buttons.forEach((button, i) => button.setAttribute('aria-pressed', String(i === index)));
    this.buttons[index].scrollIntoView({ behavior: prefersReducedMotion() ? 'auto' : 'smooth', inline: 'center', block: 'nearest' });
  }
}
