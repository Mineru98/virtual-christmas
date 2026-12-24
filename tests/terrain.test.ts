import { Matrix4, PlaneGeometry, Vector2, Vector3 } from 'three';
import { describe, expect, it } from 'vitest';
import { Motion } from '../src/player/motion';
import { HeightField, Terrain, type Collider } from '../src/world/terrain';

const at = (x: number, z: number) => new Vector3(x, 0, z);

describe('충돌', () => {
  it('원형 장애물 밖으로 밀어낸다', () => {
    const terrain = new Terrain([{ type: 'circle', x: 0, z: 0, r: 1.7 }]);
    const p = at(1, 0);
    terrain.resolve(p, 0.3);
    expect(p.x).toBeCloseTo(2);
    expect(p.z).toBeCloseTo(0);
  });

  it('회전한 상자의 가장 가까운 면으로 밀어낸다', () => {
    const box: Collider = { type: 'box', x: 5, z: 0, hx: 2, hz: 1, ry: Math.PI / 2 };
    const terrain = new Terrain([box]);
    const p = at(4.2, 0.5);
    terrain.resolve(p, 0.3);
    expect(p.x).toBeCloseTo(3.7);
    expect(p.z).toBeCloseTo(0.5);
  });

  it('비스듬한 상자를 three.js의 회전 방향으로 계산한다', () => {
    const ry = 0.6;
    const terrain = new Terrain([{ type: 'box', x: 3, z: -2, hx: 2, hz: 0.5, ry }]);
    const outside = new Vector3(0, 0, 0.85).applyMatrix4(new Matrix4().makeRotationY(ry)).add(at(3, -2));
    const inside = new Vector3(1.5, 0, 0.4).applyMatrix4(new Matrix4().makeRotationY(ry)).add(at(3, -2));
    const kept = outside.clone();
    terrain.resolve(kept, 0.3);
    expect(kept.distanceTo(outside)).toBeLessThan(1e-6);
    terrain.resolve(inside, 0.3);
    const local = inside.sub(at(3, -2)).applyMatrix4(new Matrix4().makeRotationY(-ry));
    expect(local.z).toBeCloseTo(0.8);
  });

  it('마을 경계를 벗어나지 않는다', () => {
    const terrain = new Terrain([]);
    const p = at(40, 0);
    terrain.resolve(p, 0.3);
    expect(p.x).toBeCloseTo(32);
  });
});

describe('지형 높이', () => {
  it('기울어진 면의 높이를 그대로 읽는다', () => {
    const field = new HeightField(10, 40);
    const plane = new PlaneGeometry(20, 20, 4, 4).rotateX(-Math.PI / 2);
    const position = plane.getAttribute('position');
    for (let i = 0; i < position.count; i++) position.setY(i, 1 + position.getX(i) * 0.1);
    field.rasterize(plane, new Matrix4());
    expect(field.at(0, 0)).toBeCloseTo(1, 4);
    expect(field.at(5, -3)).toBeCloseTo(1.5, 4);
    expect(field.at(-7.3, 2.2)).toBeCloseTo(0.27, 4);
  });
});

describe('이동', () => {
  const run = (motion: Motion, move: Vector2, yaw: number, seconds: number) => {
    for (let t = 0; t < seconds; t += 1 / 60) motion.update(1 / 60, move, yaw);
  };

  it('위로 밀면 카메라가 바라보는 방향으로 걷는다', () => {
    const motion = new Motion(new Terrain([]));
    motion.place(0, 13, Math.PI);
    run(motion, new Vector2(0, 0.6), Math.PI, 1);
    expect(motion.position.z).toBeLessThan(12.2);
    expect(Math.abs(motion.position.x)).toBeLessThan(0.01);
    expect(motion.gait).toBe('walk');
  });

  it('오른쪽으로 밀면 화면 오른쪽으로 걷는다', () => {
    const motion = new Motion(new Terrain([]));
    motion.place(0, 13, Math.PI);
    run(motion, new Vector2(0.6, 0), Math.PI, 1);
    expect(motion.position.x).toBeGreaterThan(0.8);
  });

  it('끝까지 밀면 뛰고, 얼음 위에서는 손을 떼도 미끄러진다', () => {
    const motion = new Motion(new Terrain([]));
    motion.place(0, 25, Math.PI);
    run(motion, new Vector2(0, 1), Math.PI, 1);
    expect(motion.gait).toBe('run');
    motion.place(18, 11, 0);
    run(motion, new Vector2(-1, 0), Math.PI, 0.1);
    motion.place(17, 11, Math.PI / 2);
    run(motion, new Vector2(1, 0), Math.PI, 1);
    const before = motion.position.x;
    run(motion, new Vector2(0, 0), Math.PI, 0.5);
    expect(motion.position.x - before).toBeGreaterThan(0.5);
    expect(motion.gait).toBe('skate');
  });
});
