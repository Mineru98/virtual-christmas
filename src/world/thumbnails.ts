import { DirectionalLight, Mesh, PerspectiveCamera, PointLight, Scene, WebGLRenderTarget, type Texture, type WebGLRenderer } from 'three';

const SIZE = 160;

/** ACES 근사식으로 밝기를 눌러 화면 색으로 바꾼다. */
const encode = (linear: number): number => {
  const x = Math.max(0, linear);
  const mapped = Math.min(1, (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
  return 255 * (mapped <= 0.0031308 ? mapped * 12.92 : 1.055 * mapped ** (1 / 2.4) - 0.055);
};

/** 물체를 한 번씩 렌더링해서 선반에 놓을 그림으로 만든다. */
export function renderThumbnails(renderer: WebGLRenderer, environment: Texture | null, objects: Mesh[]): HTMLCanvasElement[] {
  const scene = new Scene();
  scene.environment = environment;
  scene.environmentIntensity = 1.4;
  const key = new DirectionalLight('#ffd9a8', 2.6);
  key.position.set(-1, 1.6, 2);
  const rim = new PointLight('#ff9e42', 1.2, 3);
  rim.position.set(0.5, 0.2, -0.3);
  scene.add(key, rim);
  const camera = new PerspectiveCamera(24, 1, 0.05, 5);
  camera.position.set(0, 0.03, 0.78);
  camera.lookAt(0, 0.008, 0);

  const target = new WebGLRenderTarget(SIZE * 2, SIZE * 2, { samples: 4 });
  const pixels = new Uint8Array(SIZE * SIZE * 16);
  const previous = renderer.getRenderTarget();
  const alpha = renderer.getClearAlpha();
  renderer.setClearAlpha(0);
  const images = objects.map((object) => {
    scene.add(object);
    renderer.setRenderTarget(target);
    renderer.clear();
    renderer.render(scene, camera);
    renderer.readRenderTargetPixels(target, 0, 0, SIZE * 2, SIZE * 2, pixels);
    scene.remove(object);
    return toCanvas(pixels);
  });
  renderer.setRenderTarget(previous);
  renderer.setClearAlpha(alpha);
  target.dispose();
  return images;
}

function toCanvas(pixels: Uint8Array): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = SIZE * 2;
  canvas.height = SIZE * 2;
  const context = canvas.getContext('2d') as CanvasRenderingContext2D;
  const image = context.createImageData(canvas.width, canvas.height);
  for (let y = 0; y < canvas.height; y++) {
    for (let x = 0; x < canvas.width; x++) {
      const from = ((canvas.height - 1 - y) * canvas.width + x) * 4;
      const to = (y * canvas.width + x) * 4;
      const alpha = pixels[from + 3] / 255;
      for (let c = 0; c < 3; c++) image.data[to + c] = alpha > 0 ? encode(pixels[from + c] / 255 / alpha) : 0;
      image.data[to + 3] = pixels[from + 3];
    }
  }
  context.putImageData(image, 0, 0);
  return canvas;
}
