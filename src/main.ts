import './styles.css';
import { Assets } from './core/assets';
import { Engine } from './core/engine';
import { detectQuality } from './core/quality';
import { Sound } from './core/sound';
import { Game } from './game/game';
import { parseInvite } from './net/invite';
import type { Who } from './net/messages';
import { Avatar } from './player/avatar';
import { LobbyView } from './ui/lobby';
import { World } from './world/world';

const PROFILE_KEY = 'village:profile';

function savedProfile(): { name: string; who: Who } {
  try {
    const saved = JSON.parse(localStorage.getItem(PROFILE_KEY) ?? '{}') as { name?: unknown; who?: unknown };
    return { name: typeof saved.name === 'string' ? saved.name : '', who: saved.who === 'b' ? 'b' : 'a' };
  } catch {
    return { name: '', who: 'a' };
  }
}

const canvas = document.querySelector<HTMLCanvasElement>('#stage') as HTMLCanvasElement;
const ui = document.querySelector<HTMLElement>('#ui') as HTMLElement;
const profile = savedProfile();
let game: Game | null = null;

const lobby = new LobbyView({
  invited: parseInvite(location.hash) !== null,
  ...profile,
  onPick(who) {
    profile.who = who;
    game?.pick(who);
  },
  onEnter(name) {
    profile.name = name;
    localStorage.setItem(PROFILE_KEY, JSON.stringify(profile));
    game?.enter(name);
  },
});
ui.append(lobby.element);
// 화면 키보드가 올라오면 편지지와 버튼이 가려지지 않도록 가려진 높이를 CSS에 알려 준다.
const { visualViewport } = window;
visualViewport?.addEventListener('resize', () => {
  const covered = document.documentElement.clientHeight - visualViewport.height * visualViewport.scale;
  ui.style.setProperty('--keyboard', `${Math.max(0, Math.round(covered))}px`);
  ui.toggleAttribute('data-typing', covered > 120);
});
// 아이폰은 키보드가 닫힌 뒤에도 화면이 위로 밀린 채로 남을 때가 있다.
document.addEventListener('focusout', () => window.scrollTo(0, 0));

const engine = new Engine(canvas, detectQuality());
const assets = new Assets(engine.renderer);
assets.onProgress = (ratio) => (lobby.progress = Math.min(0.99, ratio));
await assets.init();
const loadAvatar = async (who: Who) => new Avatar(await assets.model(`character-${who}.glb`));
const [world, a, b] = await Promise.all([World.load(engine, assets), loadAvatar('a'), loadAvatar('b')]);
game = new Game(engine, world, { a, b }, new Sound(), lobby, ui, canvas, profile.who);
engine.start();
lobby.progress = 1;

if (import.meta.env.DEV) {
  const { exposeStats } = await import('./dev/stats');
  exposeStats(engine);
  Object.assign(window, { game, world, engine });
}
document.documentElement.dataset.ready = 'true';
