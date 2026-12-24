// 3D Builds에서 내려받은 STL을 웹에서 쓸 수 있는 크기, 방향, 삼각형 수로 바꾼다.
import { Document } from '@gltf-transform/core';
import { MeshoptSimplifier } from 'meshoptimizer';
import { BufferAttribute, BufferGeometry } from 'three';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';
import { mergeVertices, toCreasedNormals } from 'three/addons/utils/BufferGeometryUtils.js';

const CREASE = (38 * Math.PI) / 180;

/** 파일 이름별 처리 방법. size는 웹에서의 크기(m), limit은 삼각형 상한이다. */
export const stlProps = {
  'star-topper': { node: 'star', size: 0.9, limit: 1500, flat: true },
  bauble: { node: 'bauble', size: 0.22, limit: 500 },
  snowflake: { node: 'snowflake', size: 0.28, limit: 500, flat: true },
  'bell-ornament': { node: 'bell', size: 0.22, limit: 500 },
  'gift-box': { node: 'gift-box', size: 0.6, limit: 2000, box: true },
};

const extents = (geometry) => {
  geometry.computeBoundingBox();
  const { min, max } = geometry.boundingBox;
  return { min, max, size: [max.x - min.x, max.y - min.y, max.z - min.z] };
};

/** STL은 보통 Z축이 위쪽이다. 납작한 장식은 앞면이 +Z를 보도록 세운다. */
export function orient(geometry, flat) {
  const { size } = extents(geometry);
  const thinnest = size.indexOf(Math.min(...size));
  if (flat && thinnest === 2) return geometry;
  geometry.rotateX(-Math.PI / 2);
  if (flat && thinnest === 0) geometry.rotateY(Math.PI / 2);
  return geometry;
}

function weld(geometry) {
  geometry.deleteAttribute('normal');
  const { size } = extents(geometry);
  return mergeVertices(geometry, Math.max(...size) * 1e-4);
}

/** 서로 붙어 있지 않은 덩어리로 나눈다. */
export function components(geometry) {
  const index = geometry.getIndex();
  const position = geometry.getAttribute('position');
  const parent = Uint32Array.from({ length: position.count }, (_, i) => i);
  const find = (i) => {
    while (parent[i] !== i) i = parent[i] = parent[parent[i]];
    return i;
  };
  for (let i = 0; i < index.count; i += 3) {
    const a = find(index.getX(i));
    parent[find(index.getX(i + 1))] = a;
    parent[find(index.getX(i + 2))] = a;
  }
  const groups = new Map();
  for (let i = 0; i < index.count; i += 3) {
    const id = find(index.getX(i));
    if (!groups.has(id)) groups.set(id, []);
    groups.get(id).push(index.getX(i), index.getX(i + 1), index.getX(i + 2));
  }
  return [...groups.values()].map((indices) => {
    const min = [Infinity, Infinity, Infinity];
    const max = [-Infinity, -Infinity, -Infinity];
    for (const i of indices) {
      [position.getX(i), position.getY(i), position.getZ(i)].forEach((value, axis) => {
        min[axis] = Math.min(min[axis], value);
        max[axis] = Math.max(max[axis], value);
      });
    }
    return { indices, min, max, volume: (max[0] - min[0]) * (max[1] - min[1]) * (max[2] - min[2]) };
  });
}

/** 위아래로 가장 크게 떨어진 곳을 찾아 몸통과 뚜껑으로 나눈다. */
export function splitLid(parts) {
  const sorted = [...parts].sort((a, b) => a.min[1] - b.min[1]);
  let top = sorted[0].max[1];
  let best = { gap: 0, at: sorted.length };
  sorted.forEach((part, i) => {
    const gap = part.min[1] - top;
    if (i > 0 && gap > best.gap) best = { gap, at: i };
    top = Math.max(top, part.max[1]);
  });
  return { body: sorted.slice(0, best.at), lid: sorted.slice(best.at), gap: best.gap };
}

function pick(geometry, parts) {
  const source = geometry.getAttribute('position');
  const positions = new Float32Array(parts.reduce((sum, part) => sum + part.indices.length, 0) * 3);
  let at = 0;
  for (const { indices } of parts) {
    for (const i of indices) {
      positions[at++] = source.getX(i);
      positions[at++] = source.getY(i);
      positions[at++] = source.getZ(i);
    }
  }
  return new BufferGeometry().setAttribute('position', new BufferAttribute(positions, 3));
}

/** 모양을 유지하면서 삼각형을 줄이고, 꺾인 모서리는 살려서 법선을 다시 계산한다. */
export function simplify(geometry, limit) {
  const welded = weld(geometry);
  const position = welded.getAttribute('position');
  let index = Uint32Array.from(welded.getIndex().array);
  for (const error of [0.01, 0.03, 0.08, 0.2]) {
    if (index.length <= limit * 3) break;
    [index] = MeshoptSimplifier.simplify(index, position.array, 3, limit * 3, error);
  }
  if (index.length > limit * 3) [index] = MeshoptSimplifier.simplifySloppy(index, position.array, 3, limit * 3, null, 0.2);
  welded.setIndex(new BufferAttribute(index, 1));
  return mergeVertices(toCreasedNormals(welded.toNonIndexed(), CREASE));
}

function addMesh(document, buffer, name, primitives) {
  const mesh = document.createMesh(name);
  for (const { geometry, material } of primitives) {
    const attribute = (key, type) => document.createAccessor().setType(type).setArray(Float32Array.from(geometry.getAttribute(key).array)).setBuffer(buffer);
    const { count } = geometry.getAttribute('position');
    mesh.addPrimitive(
      document
        .createPrimitive()
        .setAttribute('POSITION', attribute('position', 'VEC3'))
        .setAttribute('NORMAL', attribute('normal', 'VEC3'))
        .setAttribute('COLOR_0', document.createAccessor().setType('VEC3').setArray(new Uint8Array(count * 3).fill(255)).setNormalized(true).setBuffer(buffer))
        .setIndices(document.createAccessor().setType('SCALAR').setArray(Uint32Array.from(geometry.getIndex().array)).setBuffer(buffer))
        .setMaterial(material),
    );
  }
  const node = document.createNode(name).setMesh(mesh);
  document.getRoot().listScenes()[0].addChild(node);
  return node;
}

const triangles = (geometry) => geometry.getIndex().count / 3;

/** files는 { 파일 이름: 버퍼 }이다. 있는 파일만 모아서 glTF 문서 하나로 만든다. */
export async function convertStl(files, log = console.log) {
  await MeshoptSimplifier.ready;
  const document = new Document();
  document.createScene();
  const buffer = document.createBuffer();
  const plain = document.createMaterial('ornament').setRoughnessFactor(0.2).setMetallicFactor(0.8);
  const paper = document.createMaterial('gift-paper').setBaseColorFactor([0.34, 0.017, 0.029, 1]).setRoughnessFactor(0.55).setMetallicFactor(0);
  const ribbon = document.createMaterial('gift-ribbon').setBaseColorFactor([0.74, 0.445, 0.1, 1]).setRoughnessFactor(0.35).setMetallicFactor(0.35);

  for (const [name, data] of Object.entries(files)) {
    const { node, size, limit, flat, box } = stlProps[name];
    const source = new STLLoader().parse(data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength));
    orient(source, flat);
    const { min, max, size: before } = extents(source);
    const scale = size / (box ? Math.max(before[0], before[2]) : before[1]);
    source.translate(-(min.x + max.x) / 2, box ? -min.y : -(min.y + max.y) / 2, -(min.z + max.z) / 2).scale(scale, scale, scale);

    if (!box) {
      const geometry = simplify(source, limit);
      addMesh(document, buffer, node, [{ geometry, material: plain }]);
      log(`  ${name}: 삼각형 ${triangles(source.getIndex() ? source : weld(source))} -> ${triangles(geometry)}`);
      continue;
    }

    const welded = weld(source);
    const { body, lid, gap } = splitLid(components(welded));
    // 덩어리 가운데 가장 큰 것을 상자로, 나머지를 리본으로 본다.
    const dress = (parts, share) => {
      const [largest, ...rest] = [...parts].sort((a, b) => b.volume - a.volume);
      const primitives = [{ geometry: simplify(pick(welded, [largest]), Math.round(limit * share * 0.4)), material: paper }];
      if (rest.length > 0) primitives.push({ geometry: simplify(pick(welded, rest), Math.round(limit * share * 0.6)), material: ribbon });
      return primitives;
    };
    addMesh(document, buffer, 'gift-box', dress(body, lid.length > 0 ? 0.4 : 1));
    if (lid.length === 0) {
      log(`  ${name}: 뚜껑이 몸통과 떨어져 있지 않아서 한 덩어리로 처리했습니다`);
      continue;
    }
    // 떨어뜨려 놓은 간격을 없애고, 뚜껑의 원점을 아래쪽 가운데로 옮긴다.
    const bottom = Math.min(...lid.map((part) => part.min[1]));
    const primitives = dress(lid, 0.6);
    primitives.forEach(({ geometry }) => geometry.translate(0, -bottom, 0));
    addMesh(document, buffer, 'gift-lid', primitives).setTranslation([0, bottom - gap - 0.012, 0]);
    log(`  ${name}: 몸통 ${body.length}개, 뚜껑 ${lid.length}개 부품`);
  }
  return document;
}
