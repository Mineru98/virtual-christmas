import { ACESFilmicToneMapping, AgXToneMapping, NeutralToneMapping } from 'three';
import type { Engine } from '../core/engine';

/** 자동 캡처와 성능 측정에 쓰는 값을 window에 노출한다. 개발 서버에서만 불러온다. */
export function exposeStats(engine: Engine): void {
  const { renderer } = engine;
  const tone = new URLSearchParams(location.search).get('tone');
  if (tone) renderer.toneMapping = tone === 'agx' ? AgXToneMapping : tone === 'neutral' ? NeutralToneMapping : ACESFilmicToneMapping;

  let frames = 0;
  let start = performance.now();
  let draws = { calls: 0, triangles: 0 };
  renderer.info.autoReset = false;
  engine.onUpdate(() => {
    draws = { calls: renderer.info.render.calls, triangles: renderer.info.render.triangles };
    renderer.info.reset();
    frames++;
    const now = performance.now();
    if (now - start < 1000) return;
    Object.assign(window, {
      __stats: {
        fps: Math.round((frames * 1000) / (now - start)),
        ...draws,
        textures: renderer.info.memory.textures,
        pixelRatio: Number(renderer.getPixelRatio().toFixed(2)),
      },
    });
    frames = 0;
    start = now;
  });
}
