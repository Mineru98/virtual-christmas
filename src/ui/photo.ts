import { h, icon } from './dom';

export type PhotoPose = 'heart' | 'wave' | 'cheer';

const poses: [PhotoPose, string][] = [
  ['heart', '하트'],
  ['wave', '손 흔들기'],
  ['cheer', '만세'],
];

export interface PhotoActions {
  onPose: (pose: PhotoPose) => void;
  onShoot: () => void;
  onClose: () => void;
}

/** 사진을 찍는 화면. 찍은 사진은 공유하거나 저장할 수 있다. */
export class PhotoView {
  readonly element: HTMLElement;
  /** 사진에 담기는 범위 */
  readonly frame = h('div', { class: 'frame', attrs: { 'aria-hidden': 'true' } });
  readonly shutter: HTMLButtonElement;
  private readonly flash = h('div', { class: 'flash', attrs: { 'aria-hidden': 'true' } });

  constructor(actions: PhotoActions) {
    this.shutter = h('button', { type: 'button', class: 'shutter', onclick: actions.onShoot, attrs: { 'aria-label': '사진 찍기' } });
    this.element = h(
      'div',
      { class: 'photo' },
      h('button', { type: 'button', class: 'round leave', onclick: actions.onClose, attrs: { 'aria-label': '마을로 돌아가기' } }, icon('back')),
      this.frame,
      h(
        'div',
        { class: 'photo-bar' },
        h('div', { class: 'poses', attrs: { role: 'group', 'aria-label': '포즈' } }, ...poses.map(([pose, label]) => h('button', { type: 'button', class: 'chip', onclick: () => actions.onPose(pose) }, label))),
        this.shutter,
      ),
      this.flash,
    );
  }

  blink(): void {
    this.flash.classList.remove('on');
    // 같은 애니메이션을 다시 시작하려면 스타일을 한 번 계산해야 한다.
    void this.flash.offsetWidth;
    this.flash.classList.add('on');
  }
}

/** 찍은 사진을 보여 주고 저장이나 공유로 이어 준다. */
export function photoResult(image: Blob, onClose: () => void): HTMLElement {
  const url = URL.createObjectURL(image);
  const file = new File([image], `christmas-${Date.now()}.jpg`, { type: image.type });
  const close = () => {
    URL.revokeObjectURL(url);
    onClose();
  };
  const save = async () => {
    if (navigator.canShare?.({ files: [file] })) {
      try {
        await navigator.share({ files: [file] });
      } catch {
        // 공유 창을 닫은 경우에는 사진을 그대로 보여 준다.
      }
      return;
    }
    h('a', { href: url, download: file.name }).click();
  };
  return h(
    'div',
    {
      class: 'photo-result',
      onkeydown: ({ key }) => {
        if (key === 'Escape') close();
      },
      attrs: { role: 'dialog', 'aria-modal': 'true', 'aria-label': '찍은 사진' },
    },
    h('img', { src: url, alt: '두 캐릭터를 찍은 사진' }),
    h(
      'div',
      { class: 'sheet-actions' },
      h('button', { type: 'button', class: 'primary', onclick: () => void save() }, '사진 저장하기'),
      h('button', { type: 'button', class: 'round', onclick: close, attrs: { 'aria-label': '닫기' } }, icon('close')),
    ),
  );
}
