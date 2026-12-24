const SIZE = 384;

const clamp = (v: number) => Math.max(0, Math.min(1, v));
const smooth = (from: number, to: number, v: number) => {
  const t = clamp((v - from) / (to - from));
  return t * t * (3 - 2 * t);
};

function valueNoise(seed: number): (x: number, y: number) => number {
  const table = Float32Array.from({ length: 4096 }, (_, i) => {
    const s = Math.sin((i + 1) * 127.1 + seed * 311.7) * 43758.5453;
    return s - Math.floor(s);
  });
  const at = (x: number, y: number) => table[((x & 63) << 6) | (y & 63)];
  return (x, y) => {
    const ix = Math.floor(x);
    const iy = Math.floor(y);
    const fx = smooth(0, 1, x - ix);
    const fy = smooth(0, 1, y - iy);
    const top = at(ix, iy) * (1 - fx) + at(ix + 1, iy) * fx;
    const bottom = at(ix, iy + 1) * (1 - fx) + at(ix + 1, iy + 1) * fx;
    return top * (1 - fy) + bottom * fy;
  };
}

/** 유리에 눈덩이가 부딪혀 퍼진 모양을 그린다. 부를 때마다 모양이 조금씩 다르다. */
export function drawSplat(): HTMLCanvasElement {
  const noise = valueNoise(Math.random() * 100);
  const canvas = document.createElement('canvas');
  canvas.width = SIZE;
  canvas.height = SIZE;
  const context = canvas.getContext('2d') as CanvasRenderingContext2D;
  const image = context.createImageData(SIZE, SIZE);
  const drops = Array.from({ length: 26 }, () => {
    const angle = Math.random() * Math.PI * 2;
    const distance = 0.52 + Math.random() * 0.42;
    return { x: Math.cos(angle) * distance, y: Math.sin(angle) * distance, r: 0.012 + Math.random() ** 2 * 0.055 };
  });
  for (let row = 0; row < SIZE; row++) {
    for (let column = 0; column < SIZE; column++) {
      const x = (column / SIZE) * 2 - 1;
      const y = (row / SIZE) * 2 - 1;
      const radius = Math.hypot(x, y);
      const angle = Math.atan2(y, x);
      // 바깥으로 튄 줄기는 각도에 따라 길이가 달라진다.
      const spikes = noise(Math.cos(angle) * 3.4 + 20, Math.sin(angle) * 3.4 + 20) * 0.34 + noise(Math.cos(angle) * 9 + 40, Math.sin(angle) * 9 + 40) * 0.2;
      const grain = noise(column * 0.09, row * 0.09) * 0.6 + noise(column * 0.27, row * 0.27) * 0.4;
      let cover = smooth(0.06, -0.09, radius - 0.24 - spikes + (grain - 0.5) * 0.16);
      for (const drop of drops) {
        const gap = Math.hypot(x - drop.x, y - drop.y);
        if (gap < drop.r * 1.5) cover = Math.max(cover, smooth(drop.r * 1.4, drop.r * 0.6, gap + (grain - 0.5) * 0.02));
      }
      if (cover <= 0) continue;
      const light = 0.84 + (grain - 0.5) * 0.34 - y * 0.05;
      const index = (row * SIZE + column) * 4;
      image.data[index] = 255 * clamp(light * 0.99);
      image.data[index + 1] = 255 * clamp(light);
      image.data[index + 2] = 255 * clamp(light * 1.05);
      image.data[index + 3] = 255 * cover * (0.72 + 0.28 * smooth(0.62, 0.2, radius));
    }
  }
  context.putImageData(image, 0, 0);
  return canvas;
}
