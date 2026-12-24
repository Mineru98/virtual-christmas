import type { StickView } from '../player/input';
import { h, icon, type IconName } from './dom';
import { drawSplat } from './splat';

export interface HudActions {
  onPartner: () => void;
  onPhoto: () => void;
  onLetter: () => void;
  onMute: (muted: boolean) => void;
  onThrow: () => void;
}

export interface PartnerView {
  name: string;
  status: string;
  connected: boolean;
}

const QUIET_AFTER_MS = 4000;
const TOAST_MS = 3600;
const ASK_MS = 11000;
/** 걷는 방법을 보여 주는 시간, 처음 걷기 시작한 뒤 다음 안내를 띄울 때까지의 시간, 그 안내를 보여 주는 시간 */
const HINT_MS = 7000;
const TIP_DELAY_MS = 2600;
const TIP_MS = 6500;
const HOW_TO_WALK = matchMedia('(hover: hover) and (pointer: fine)').matches ? '방향키나 WASD로 걷기' : '화면을 끌어서 걷기';
/** 행동 버튼과 화면 가장자리 사이에 남기는 간격(px) */
const PROMPT_MARGIN = 14;

/** 마을을 걸어 다닐 때의 화면. 평소에는 상대 이름표와 작은 버튼 두 개만 보인다. */
export class HudView {
  readonly element: HTMLElement;
  /** 다른 화면에서도 보이도록 HUD 바깥에 따로 붙인다. */
  readonly overlay: HTMLElement;
  private readonly partnerName = h('b');
  private readonly partnerStatus = h('small');
  private readonly partner: HTMLButtonElement;
  private readonly prompt: HTMLButtonElement;
  private readonly side: HTMLButtonElement;
  private readonly throwButton: HTMLButtonElement;
  private readonly stick: HTMLElement;
  private readonly knob = h('i');
  private readonly hint = h('p', { class: 'hint' }, HOW_TO_WALK);
  private readonly menuToggle = h('button', { type: 'button', class: 'round', attrs: { 'aria-label': '메뉴', 'aria-expanded': 'false' } }, icon('more'));
  private readonly toast = h('p', { class: 'toast', attrs: { role: 'status', 'data-visible': 'false' } });
  private act: () => void = () => {};
  private sideAct: () => void = () => {};
  private walked = false;
  private hintTimer = 0;
  private promptLabel = '';
  private promptHalf = 0;
  private quietTimer = 0;
  private toastTimer = 0;
  private dismissAsk: () => void = () => {};
  /** 상대의 요청에 답하는 중이면 true */
  asking = false;

  constructor(actions: HudActions) {
    this.partner = h('button', { type: 'button', class: 'tag', onclick: actions.onPartner }, h('span', { attrs: { style: 'min-width: 0' } }, this.partnerName, this.partnerStatus));
    this.prompt = h('button', { type: 'button', class: 'prompt', hidden: true, onclick: () => this.act() });
    this.side = h('button', { type: 'button', class: 'side', hidden: true, onclick: () => this.sideAct() });
    this.throwButton = h('button', { type: 'button', class: 'round throw', onclick: actions.onThrow, attrs: { 'aria-label': '눈 뭉쳐 던지기' } }, icon('snowball'));
    this.stick = h('div', { class: 'stick', hidden: true, attrs: { 'aria-hidden': 'true' } }, this.knob);
    this.element = h(
      'div',
      { class: 'hud' },
      this.partner,
      this.menu(actions),
      this.stick,
      this.hint,
      this.prompt,
      this.side,
      this.throwButton,
    );
    this.overlay = h('div', { class: 'overlay' }, this.toast);
    window.addEventListener('pointerdown', () => this.wake(), { passive: true });
    this.wake();
  }

  private menu(actions: HudActions): HTMLElement {
    const items = h('div', { class: 'items', hidden: true });
    const toggle = this.menuToggle;
    let isOpen = false;
    const setOpen = (open: boolean) => {
      isOpen = open;
      items.hidden = !open;
      toggle.setAttribute('aria-expanded', String(open));
      toggle.replaceChildren(icon(open ? 'close' : 'more'));
    };
    toggle.onclick = () => setOpen(!isOpen);
    const item = (name: IconName, text: string, run: () => void) =>
      h(
        'button',
        {
          type: 'button',
          class: 'item',
          onclick: () => {
            setOpen(false);
            run();
          },
        },
        text,
        icon(name),
      );
    let muted = false;
    const sound = item('sound', '소리 끄기', () => {
      muted = !muted;
      sound.replaceChildren(muted ? '소리 켜기' : '소리 끄기', icon(muted ? 'mute' : 'sound'));
      actions.onMute(muted);
    });
    items.append(item('camera', '사진 찍기', actions.onPhoto), item('letter', '편지 쓰기', actions.onLetter), sound);
    const onkeydown = ({ key }: KeyboardEvent) => {
      if (key !== 'Escape' || !isOpen) return;
      setOpen(false);
      toggle.focus();
    };
    return h('div', { class: 'menu', onkeydown }, toggle, items);
  }

  setPartner({ name, status, connected }: PartnerView): void {
    this.partnerName.textContent = name;
    this.partnerStatus.textContent = status;
    this.partner.dataset.state = connected ? 'connected' : 'waiting';
  }

  setStick(stick: StickView): void {
    this.stick.hidden = !stick.active;
    if (!stick.active) return;
    this.stick.style.transform = `translate(${stick.x}px, ${stick.y}px)`;
    this.knob.style.transform = `translate(${stick.dx}px, ${stick.dy}px)`;
  }

  /** 들어온 직후에 걷는 방법을 알려 준다. */
  showHint(): void {
    this.hintTimer = window.setTimeout(() => this.hideHint(), HINT_MS);
  }

  hideHint(): void {
    window.clearTimeout(this.hintTimer);
    this.hint.hidden = true;
  }

  /** 처음 걷기 시작하면 갈 만한 곳을 한 번만 알려 준다. */
  guide(): void {
    if (this.walked) return;
    this.walked = true;
    this.hideHint();
    this.hintTimer = window.setTimeout(() => {
      this.hint.textContent = '반짝이는 곳에 가 보세요';
      this.hint.hidden = false;
      this.hintTimer = window.setTimeout(() => this.hideHint(), TIP_MS);
    }, TIP_DELAY_MS);
  }

  /** 가까이 있는 대상 옆에 행동 버튼을 띄운다. label이 null이면 숨긴다. */
  setPrompt(label: string | null, x = 0, y = 0, act: () => void = () => {}): void {
    this.act = act;
    if (label !== this.promptLabel || this.prompt.hidden !== (label === null)) {
      this.promptLabel = label ?? '';
      this.prompt.textContent = this.promptLabel;
      this.prompt.hidden = label === null;
      this.promptHalf = this.prompt.offsetWidth / 2;
    }
    if (label === null) return;
    const edge = this.promptHalf + PROMPT_MARGIN;
    const inside = Math.max(edge, Math.min(window.innerWidth - edge, x));
    this.prompt.style.transform = `translate(${Math.round(inside)}px, ${Math.round(y)}px) translate(-50%, -50%)`;
  }

  /** 화면 아래 가운데의 보조 버튼. 하던 일을 그만두거나, 놀거리에 밀린 손잡기를 보여 준다. */
  setSide(label: string | null, act: () => void = () => {}): void {
    this.sideAct = act;
    if (label === (this.side.hidden ? null : this.side.textContent)) return;
    this.side.hidden = label === null;
    this.side.textContent = label;
    if (label !== null) this.hideHint();
  }

  /** 두 손을 쓰는 중에는 눈덩이를 던질 수 없으므로 버튼을 숨긴다. */
  set canThrow(value: boolean) {
    if (this.throwButton.hidden === value) this.throwButton.hidden = !value;
  }

  say(text: string): void {
    this.toast.textContent = text;
    this.toast.dataset.visible = 'true';
    window.clearTimeout(this.toastTimer);
    this.toastTimer = window.setTimeout(() => (this.toast.dataset.visible = 'false'), TOAST_MS);
  }

  /** 상대의 요청에 답한다. 답하지 않으면 거절로 처리한다. */
  ask(text: string, yes: string, no: string, answer: (accepted: boolean) => void): void {
    this.dismissAsk();
    let timer = 0;
    this.asking = true;
    const finish = (accepted: boolean) => {
      this.asking = false;
      window.clearTimeout(timer);
      card.remove();
      this.dismissAsk = () => {};
      answer(accepted);
    };
    const card = h(
      'div',
      { class: 'ask', tabIndex: -1, attrs: { role: 'alertdialog', 'aria-label': text } },
      h('p', {}, text),
      h('button', { type: 'button', class: 'secondary', onclick: () => finish(false) }, no),
      h('button', { type: 'button', class: 'primary', onclick: () => finish(true) }, yes),
    );
    timer = window.setTimeout(() => finish(false), ASK_MS);
    this.dismissAsk = () => finish(false);
    this.overlay.append(card);
    card.focus({ preventScroll: true });
  }

  /** 창을 닫은 뒤 초점을 창을 열었던 버튼으로 돌려준다. 그 버튼이 사라졌으면 메뉴로 옮긴다. */
  restoreFocus(opener: Element | null): void {
    const visible = opener instanceof HTMLElement && this.element.contains(opener) && opener.offsetParent !== null;
    (visible ? opener : this.menuToggle).focus({ preventScroll: true });
  }

  /** 눈덩이에 맞았을 때 화면에 눈이 묻었다가 흘러내린다. */
  splat(): void {
    navigator.vibrate?.(60);
    const element = drawSplat();
    element.className = 'splat';
    element.setAttribute('aria-hidden', 'true');
    element.style.left = `${38 + Math.random() * 24}%`;
    element.style.top = `${32 + Math.random() * 18}%`;
    this.overlay.append(element);
    window.setTimeout(() => element.remove(), 2600);
  }

  private wake(): void {
    this.element.dataset.quiet = 'false';
    window.clearTimeout(this.quietTimer);
    this.quietTimer = window.setTimeout(() => (this.element.dataset.quiet = 'true'), QUIET_AFTER_MS);
  }
}
