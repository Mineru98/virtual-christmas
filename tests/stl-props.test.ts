import { BoxGeometry, CylinderGeometry, Group, Mesh, SphereGeometry, TorusGeometry } from 'three';
import { STLExporter } from 'three/addons/exporters/STLExporter.js';
import { describe, expect, it } from 'vitest';
// @ts-expect-error 변환 스크립트는 타입 선언이 없는 자바스크립트 파일이다.
import { convertStl } from '../scripts/stl-props.mjs';

const toStl = (object: Mesh | Group): Uint8Array => {
  object.updateMatrixWorld(true);
  const view = new STLExporter().parse(object, { binary: true }) as DataView;
  return new Uint8Array(view.buffer, view.byteOffset, view.byteLength);
};

interface Measured {
  triangles: number;
  size: number[];
  min: number[];
  materials: string[];
  y: number;
}

async function convert(files: Record<string, Uint8Array>): Promise<Record<string, Measured>> {
  const document = await convertStl(files, () => {});
  const result: Record<string, Measured> = {};
  for (const node of document.getRoot().listNodes()) {
    const min = [Infinity, Infinity, Infinity];
    const max = [-Infinity, -Infinity, -Infinity];
    let triangles = 0;
    const materials: string[] = [];
    for (const primitive of node.getMesh().listPrimitives()) {
      const position = primitive.getAttribute('POSITION');
      position.getMin([]).forEach((v: number, i: number) => (min[i] = Math.min(min[i], v)));
      position.getMax([]).forEach((v: number, i: number) => (max[i] = Math.max(max[i], v)));
      triangles += primitive.getIndices().getCount() / 3;
      materials.push(primitive.getMaterial().getName());
    }
    result[node.getName()] = { triangles, min, size: max.map((v, i) => v - min[i]), materials, y: node.getTranslation()[1] };
  }
  return result;
}

describe('3D Builds STL 변환', () => {
  it('구슬을 정해진 크기로 맞추고 삼각형을 줄인다', async () => {
    const { bauble } = await convert({ bauble: toStl(new Mesh(new SphereGeometry(40, 96, 64))) });
    expect(bauble.size[1]).toBeCloseTo(0.22, 2);
    expect(bauble.triangles).toBeLessThanOrEqual(500);
    expect(bauble.triangles).toBeGreaterThan(200);
  });

  it.each([
    ['바닥에 눕힌 경우', 0],
    ['세워 둔 경우', Math.PI / 2],
  ])('납작한 눈꽃은 %s에도 앞면이 정면을 본다', async (_, tilt) => {
    const flake = new Mesh(new CylinderGeometry(50, 50, 5, 6).rotateX(Math.PI / 2 + tilt));
    const { snowflake } = await convert({ snowflake: toStl(flake) });
    expect(snowflake.size[1]).toBeCloseTo(0.28, 2);
    expect(snowflake.size[2]).toBeLessThan(0.05);
  });

  it('선물 상자의 몸통, 뚜껑, 리본을 나누고 뚜껑을 닫은 위치에 놓는다', async () => {
    const box = new Group();
    const add = (mesh: Mesh, z: number) => {
      mesh.position.z = z;
      box.add(mesh);
    };
    add(new Mesh(new BoxGeometry(200, 200, 140)), 70);
    add(new Mesh(new BoxGeometry(212, 212, 40)), 190);
    add(new Mesh(new TorusGeometry(26, 7, 12, 32)), 222);
    const parts = await convert({ 'gift-box': toStl(box) });
    const { 'gift-box': body, 'gift-lid': lid } = parts;
    expect(Math.max(body.size[0], lid.size[0])).toBeCloseTo(0.6, 2);
    expect(body.min[1]).toBeCloseTo(0, 3);
    expect(body.materials).toEqual(['gift-paper']);
    expect(lid.materials).toEqual(['gift-paper', 'gift-ribbon']);
    expect(lid.min[1]).toBeCloseTo(0, 3);
    expect(lid.y).toBeCloseTo(body.size[1] - 0.012, 2);
  });

  it('뚜껑이 붙어 있으면 상자 하나로 처리한다', async () => {
    const parts = await convert({ 'gift-box': toStl(new Mesh(new BoxGeometry(200, 200, 200))) });
    expect(Object.keys(parts)).toEqual(['gift-box']);
  });
});
