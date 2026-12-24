import { Vector3 } from 'three';
import type { Engine } from '../core/engine';
import type { OrnamentKind, Ornaments } from '../net/messages';
import type { Sync } from '../net/sync';
import type { Shot } from '../player/camera-rig';
import type { Input } from '../player/input';
import type { World } from '../world/world';

const TAP_RADIUS = 48;
const MIN_HEIGHT = 1.7;
const MAX_HEIGHT = 9.6;

interface Choice {
  kind: OrnamentKind;
  color: number;
}

/** 트리를 돌아보면서 가지를 눌러 장식을 다는 동안의 카메라와 입력 */
export class DecorateMode {
  readonly shot: Shot = { position: new Vector3(), target: new Vector3() };
  /** 카메라가 트리를 바라보는 방위각 */
  angle = 0;
  private height = 2.6;
  private readonly point = new Vector3();
  private readonly toCamera = new Vector3();

  constructor(
    private readonly engine: Engine,
    private readonly world: World,
    private readonly input: Input,
  ) {}

  start(from: Vector3): void {
    this.angle = Math.atan2(from.x, from.z);
    this.height = 3.5;
    this.frame();
  }

  update(dt: number): void {
    const { look, arrows } = this.input;
    this.angle += arrows.x * dt - look.x * 0.0048;
    this.height = Math.max(MIN_HEIGHT, Math.min(MAX_HEIGHT, this.height + arrows.y * dt * 2.4 + look.y * 0.011));
    look.set(0, 0);
    this.frame();
  }

  private frame(): void {
    const foliage = 4.4 * Math.max(0.12, 1 - (this.height - 0.9) / 11.4);
    const radius = foliage + 3.5;
    const sin = Math.sin(this.angle);
    const cos = Math.cos(this.angle);
    this.shot.position.set(sin * radius, this.height + 0.35, cos * radius);
    this.shot.target.set(sin * foliage * 0.4, this.height - 0.12, cos * foliage * 0.4);
  }

  /** 누른 자리에서 가장 가까운 가지에 장식을 달거나, 내가 단 장식을 뗀다. */
  tap(x: number, y: number, sync: Sync, { kind, color }: Choice): 'hung' | 'removed' | 'theirs' | 'missed' {
    const id = this.nearest(x, y, TAP_RADIUS, sync.ornaments);
    if (id === null) return 'missed';
    if (id in sync.ornaments) return sync.takeDown(id) ? 'removed' : 'theirs';
    return sync.hang(id, [kind, color]) ? 'hung' : 'missed';
  }

  /** 화면 가운데에서 가장 가까운 빈 가지에 단다. 키보드로 장식할 때 사용한다. */
  hangInMiddle(sync: Sync, { kind, color }: Choice): boolean {
    const id = this.nearest(window.innerWidth / 2, window.innerHeight * 0.4, Infinity, sync.ornaments, true);
    return id !== null && sync.hang(id, [kind, color]);
  }

  private nearest(x: number, y: number, radius: number, taken: Ornaments, onlyFree = false): string | null {
    const { ornaments, tree } = this.world;
    let best: string | null = null;
    let shortest = radius;
    tree.anchors.ornaments.forEach(([ax, ay, az, nx, ny, nz], index) => {
      const id = String(index);
      if (onlyFree && id in taken) return;
      this.point.set(ax + nx * 0.1, ay + ny * 0.1, az + nz * 0.1);
      this.toCamera.copy(this.engine.camera.position).sub(this.point).normalize();
      if (this.toCamera.x * nx + this.toCamera.y * ny + this.toCamera.z * nz < 0.3) return;
      if (id in taken) ornaments.worldPosition(id, this.point);
      const screen = this.engine.project(this.point);
      if (!screen) return;
      const distance = Math.hypot(screen.x - x, screen.y - y);
      if (distance >= shortest) return;
      shortest = distance;
      best = id;
    });
    return best;
  }
}
