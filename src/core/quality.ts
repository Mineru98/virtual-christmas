export type Tier = 0 | 1 | 2;

export interface Quality {
  tier: Tier;
  /** 시작 해상도 배율. 프레임이 느려지면 minPixelRatio까지 낮춘다. */
  maxPixelRatio: number;
  minPixelRatio: number;
  /** HDR 버퍼와 블룸을 사용한다. */
  hdr: boolean;
  antialias: boolean;
  snowflakes: number;
  detailedFoliage: boolean;
}

const presets: Record<Tier, Omit<Quality, 'tier'>> = {
  0: { maxPixelRatio: 1.25, minPixelRatio: 0.75, hdr: false, antialias: false, snowflakes: 700, detailedFoliage: false },
  1: { maxPixelRatio: 1.6, minPixelRatio: 0.9, hdr: false, antialias: true, snowflakes: 1300, detailedFoliage: false },
  2: { maxPixelRatio: 2, minPixelRatio: 1, hdr: true, antialias: true, snowflakes: 2400, detailedFoliage: true },
};

function gpuName(): string {
  const gl = document.createElement('canvas').getContext('webgl2');
  if (!gl) return '';
  const info = gl.getExtension('WEBGL_debug_renderer_info');
  const name = info ? String(gl.getParameter(info.UNMASKED_RENDERER_WEBGL)) : '';
  gl.getExtension('WEBGL_lose_context')?.loseContext();
  return name;
}

function guessTier(): Tier {
  if (!matchMedia('(pointer: coarse)').matches) return 2;
  const memory = (navigator as { deviceMemory?: number }).deviceMemory;
  if (memory !== undefined && memory <= 3) return 0;
  const gpu = gpuName();
  if (/Apple/i.test(gpu)) return navigator.hardwareConcurrency >= 6 ? 2 : 1;
  const adreno = /Adreno\D*(\d{3})/.exec(gpu);
  if (adreno) return Number(adreno[1]) >= 730 ? 2 : Number(adreno[1]) >= 640 ? 1 : 0;
  return /Immortalis|Xclipse|Mali-G[67]1[05]|Mali-G7[12]\d/i.test(gpu) ? 2 : 1;
}

/** 주소에 ?q=0, 1, 2를 붙이면 단계를 직접 지정할 수 있다. */
export function detectQuality(): Quality {
  const forced = new URLSearchParams(location.search).get('q');
  const tier = forced !== null && /^[012]$/.test(forced) ? (Number(forced) as Tier) : guessTier();
  const preset = presets[tier];
  return { tier, ...preset, maxPixelRatio: Math.min(preset.maxPixelRatio, window.devicePixelRatio) };
}
