// assets-src/export의 원본을 압축해서 public/models에 저장한다: npm run assets [-- 항목 이름...]
import { mkdir, readFile, stat, writeFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS, KHRTextureBasisu } from '@gltf-transform/extensions';
import { dedup, listTextureSlots, meshopt, prune, resample } from '@gltf-transform/functions';
import { MeshoptDecoder, MeshoptEncoder } from 'meshoptimizer';
import sharp from 'sharp';
import { encodeToKTX2 } from 'ktx2-encoder';
import { FloatType } from 'three';
import { EXRLoader } from 'three/addons/loaders/EXRLoader.js';
import { convertStl, stlProps } from './stl-props.mjs';

const root = resolve(import.meta.dirname, '..');
const source = join(root, 'assets-src/export');
const target = join(root, 'public/models');
const manifestFile = join(target, 'manifest.json');
const manifest = existsSync(manifestFile) ? JSON.parse(await readFile(manifestFile, 'utf8')) : {};

await mkdir(target, { recursive: true });
await MeshoptEncoder.ready;
await MeshoptDecoder.ready;

const io = new NodeIO()
  .registerExtensions(ALL_EXTENSIONS)
  .registerDependencies({ 'meshopt.encoder': MeshoptEncoder, 'meshopt.decoder': MeshoptDecoder });

const imageDecoder = async (buffer) => {
  const { data, info } = await sharp(buffer).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  return { width: info.width, height: info.height, data: new Uint8Array(data) };
};

/** 인코더가 조각마다 남기는 로그를 숨긴다. */
async function quietly(task, ...args) {
  const { log } = console;
  console.log = () => {};
  try {
    return await task(...args);
  } finally {
    console.log = log;
  }
}

async function halve(image) {
  const { width } = await sharp(image).metadata();
  return new Uint8Array(await sharp(image).resize({ width: width / 2 }).png().toBuffer());
}

/** half에 맞는 용도의 텍스처는 가로세로를 절반으로 줄인다. */
async function compressTextures(document, half = /normal/) {
  for (const texture of document.getRoot().listTextures()) {
    const slots = listTextureSlots(texture);
    const isColor = slots.some((slot) => /baseColor|emissive/.test(slot));
    const isNormal = slots.some((slot) => /normal/.test(slot));
    const image = slots.some((slot) => half.test(slot)) ? await halve(texture.getImage()) : texture.getImage();
    const encoded = await quietly(encodeToKTX2, image, {
      imageDecoder,
      enableDebug: false,
      isUASTC: isNormal,
      isNormalMap: isNormal,
      isPerceptual: isColor,
      isSetKTX2SRGBTransferFunc: isColor,
      generateMipmap: true,
      isKTX2File: true,
      needSupercompression: true,
      enableRDO: isNormal,
      rdoQualityLevel: 1.6,
      uastcLDRQualityLevel: 2,
      qualityLevel: 230,
      compressionLevel: 3,
    });
    console.log(`  ${texture.getName()} ${Math.round(image.byteLength / 1024)} KB -> ${Math.round(encoded.byteLength / 1024)} KB`);
    texture.setImage(encoded).setMimeType('image/ktx2');
  }
  document.createExtension(KHRTextureBasisu).setRequired(true);
}

async function save(name, bytes) {
  await writeFile(join(target, name), bytes);
  manifest[name] = (await stat(join(target, name))).size;
  console.log(`${name} ${Math.round(manifest[name] / 1024)} KB`);
}

/** 가까운 전구가 잎을 비추는 양을 전구 묶음 3개로 나누어 정점마다 계산한다. */
function bakeBulbLight(document, primitive, lights) {
  const reach = 1.1;
  const cells = new Map();
  const key = (x, y, z) => `${Math.floor(x / reach)},${Math.floor(y / reach)},${Math.floor(z / reach)}`;
  lights.forEach(([x, y, z], index) => {
    const id = key(x, y, z);
    if (!cells.has(id)) cells.set(id, []);
    cells.get(id).push([x, y, z, index % 3]);
  });

  const position = primitive.getAttribute('POSITION');
  const normal = primitive.getAttribute('NORMAL');
  const result = new Float32Array(position.getCount() * 3);
  const p = [0, 0, 0];
  const n = [0, 0, 0];
  for (let i = 0; i < position.getCount(); i++) {
    position.getElement(i, p);
    normal.getElement(i, n);
    const sum = [0, 0, 0];
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dz = -1; dz <= 1; dz++) {
          for (const [x, y, z, group] of cells.get(key(p[0] + dx * reach, p[1] + dy * reach, p[2] + dz * reach)) ?? []) {
            const lx = x - p[0];
            const ly = y - p[1];
            const lz = z - p[2];
            const distance = Math.hypot(lx, ly, lz);
            if (distance >= reach) continue;
            const facing = Math.abs(lx * n[0] + ly * n[1] + lz * n[2]) / Math.max(distance, 1e-3);
            const window = (1 - distance / reach) ** 2;
            sum[group] += ((0.4 + 0.6 * facing) * window) / (0.02 + distance * distance);
          }
        }
      }
    }
    for (let g = 0; g < 3; g++) result[i * 3 + g] = 1 - Math.exp(-sum[g] * 0.055);
  }
  const mean = result.reduce((a, b) => a + b, 0) / result.length;
  console.log(`  전구 빛 평균 ${mean.toFixed(3)}`);
  primitive.setAttribute('_BULB', document.createAccessor().setType('VEC3').setArray(result).setBuffer(position.getBuffer()));
}

function shrinkColors(primitive) {
  const color = primitive.getAttribute('COLOR_0');
  const values = color?.getArray();
  if (!(values instanceof Uint16Array)) return;
  color.setArray(Uint8Array.from(values, (v) => Math.round(v / 257))).setNormalized(true);
}

async function buildTree() {
  if (!existsSync(join(source, 'tree.glb'))) return;
  console.log('tree');
  const anchors = JSON.parse(await readFile(join(source, 'tree-anchors.json'), 'utf8'));
  const round = (v) => Math.round(v * 1000) / 1000;
  await save(
    'tree.json',
    JSON.stringify({
      topper: anchors.topper.p.map(round),
      ornaments: anchors.ornaments.map(({ p, n }) => [...p, ...n].map(round)),
      lights: anchors.lights.map((p) => p.map(round)),
    }),
  );

  const document = await io.read(join(source, 'tree.glb'));
  for (const node of document.getRoot().listNodes()) {
    for (const primitive of node.getMesh()?.listPrimitives() ?? []) {
      shrinkColors(primitive);
      if (node.getName() !== 'tree-planter') bakeBulbLight(document, primitive, anchors.lights);
    }
  }
  await compressTextures(document);
  await document.transform(dedup(), prune({ keepAttributes: true }), meshopt({ encoder: MeshoptEncoder, level: 'medium', quantizeGeneric: 8 }));
  await save('tree.glb', await io.writeBinary(document));
}

const lightKinds = ['sky', 'lamp', 'tree', 'fire'];
/** 웹에서 쓰는 라이트맵의 크기. 이보다 크게 구운 파일은 평균을 내서 줄인다. */
const LIGHT_SIZE = 1024;

function readExr(buffer) {
  const { data, width, height } = new EXRLoader().setDataType(FloatType).parse(buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength));
  const channels = data.length / (width * height);
  const step = width / LIGHT_SIZE;
  if (!Number.isInteger(step)) throw new Error(`라이트맵의 크기는 ${LIGHT_SIZE}의 배수여야 합니다`);
  // EXRLoader는 아래 줄부터 읽으므로 glTF의 UV 방향에 맞게 위아래를 뒤집는다.
  return Float32Array.from({ length: LIGHT_SIZE ** 2 }, (_, i) => {
    const x = (i % LIGHT_SIZE) * step;
    const y = Math.floor(i / LIGHT_SIZE) * step;
    let sum = 0;
    for (let v = 0; v < step; v++) for (let u = 0; u < step; u++) sum += data[((height - 1 - y - v) * width + x + u) * channels];
    return sum / step ** 2;
  });
}

/**
 * 조명 네 종류의 밝기를 텍스처 한 장의 RGBA에 나누어 담는다.
 * 어두운 부분의 단계가 뭉개지지 않도록 제곱근으로 저장하고, 셰이더에서 제곱해서 되돌린다.
 */
async function buildLightMask(group) {
  const files = lightKinds.map((kind) => join(root, `assets-src/bakes/${group}-${kind}.exr`));
  if (!files.every((file) => existsSync(file))) throw new Error(`assets-src/bakes에 ${group} 라이트맵이 모두 있어야 합니다`);
  const layers = await Promise.all(files.map(async (file) => readExr(await readFile(file))));
  const pixels = new Uint8Array(LIGHT_SIZE ** 2 * 4);
  const scale = layers.map((light, layer) => {
    const sorted = light.filter((_, i) => i % 16 === 0).sort();
    const limit = Math.max(sorted[Math.floor(sorted.length * 0.998)] * 1.1, 1e-4);
    light.forEach((value, i) => (pixels[i * 4 + layer] = Math.round(255 * Math.sqrt(Math.min(1, Math.max(0, value / limit))))));
    return Math.round(limit * 1e4) / 1e4;
  });
  const png = await sharp(pixels, { raw: { width: LIGHT_SIZE, height: LIGHT_SIZE, channels: 4 } }).png().toBuffer();
  const encoded = await quietly(encodeToKTX2, new Uint8Array(png), {
    imageDecoder,
    enableDebug: false,
    isUASTC: true,
    isPerceptual: false,
    isSetKTX2SRGBTransferFunc: false,
    generateMipmap: true,
    isKTX2File: true,
    needSupercompression: true,
    enableRDO: true,
    rdoQualityLevel: 0.8,
    uastcLDRQualityLevel: 2,
  });
  await save(`${group}-light.ktx2`, encoded);
  return scale;
}

/** 광장에서 눈이 끝나는 선까지의 거리를 그린다. 가로세로 32 m를 담으며, 흰색이 0.6 m이다. */
async function snowEdgeMap(document) {
  const size = 512;
  const span = 32;
  const limit = 0.6;
  const [snow] = document.getRoot().listNodes().find((node) => node.getName() === 'static-terrain-snow').getMesh().listPrimitives();
  const position = snow.getAttribute('POSITION');
  const index = snow.getIndices().getArray();
  const point = (i) => position.getElement(i, []);
  const key = (i) => point(i).map((v) => Math.round(v * 1000)).join();
  // 삼각형 하나에만 속한 모서리가 눈이 끝나는 선이다.
  const edges = new Map();
  for (let i = 0; i < index.length; i += 3) {
    for (let k = 0; k < 3; k++) {
      const pair = [index[i + k], index[i + ((k + 1) % 3)]];
      const id = pair.map(key).sort().join('|');
      edges.set(id, edges.has(id) ? null : pair);
    }
  }
  const reach = Math.ceil((limit / span) * size) + 1;
  const pixel = (v) => (v / span + 0.5) * size - 0.5;
  const distance = new Float32Array(size * size).fill(limit);
  for (const edge of edges.values()) {
    if (!edge) continue;
    const [[ax, , az], [bx, , bz]] = edge.map(point);
    if (Math.hypot(ax, az) > span / 2) continue;
    const length = (bx - ax) ** 2 + (bz - az) ** 2;
    const [left, right] = [Math.min(ax, bx), Math.max(ax, bx)].map(pixel);
    const [top, bottom] = [Math.min(az, bz), Math.max(az, bz)].map(pixel);
    for (let row = Math.max(0, Math.floor(top) - reach); row <= Math.min(size - 1, bottom + reach); row++) {
      for (let column = Math.max(0, Math.floor(left) - reach); column <= Math.min(size - 1, right + reach); column++) {
        const x = ((column + 0.5) / size - 0.5) * span;
        const z = ((row + 0.5) / size - 0.5) * span;
        const t = Math.max(0, Math.min(1, ((x - ax) * (bx - ax) + (z - az) * (bz - az)) / length));
        const gap = Math.hypot(x - ax - (bx - ax) * t, z - az - (bz - az) * t);
        if (gap < distance[row * size + column]) distance[row * size + column] = gap;
      }
    }
  }
  const pixels = Uint8Array.from(distance, (v) => Math.round((v / limit) * 255));
  return new Uint8Array(await sharp(pixels, { raw: { width: size, height: size, channels: 1 } }).png().toBuffer());
}

async function prepareVillage(document) {
  const material = (name) => document.getRoot().listMaterials().find((item) => item.getName() === name);
  material('glow').setBaseColorTexture(null);
  material('cobble').setOcclusionTexture(document.createTexture('snow-edge').setMimeType('image/png').setImage(await snowEdgeMap(document)));
}

async function buildVillage() {
  if (!existsSync(join(source, 'village.glb'))) return;
  console.log('village');
  const light = {};
  for (const group of ['terrain', 'buildings']) light[group] = await buildLightMask(group);
  const read = async (name) => (existsSync(join(source, name)) ? JSON.parse(await readFile(join(source, name), 'utf8')) : []);
  await save('village.json', JSON.stringify({ light, colliders: await read('colliders.json'), forest: await read('forest.json') }));
  await compressModel('village.glb', { isPart: (name) => ['bell', 'bell-rope', 'switch-left', 'switch-right'].includes(name), prepare: prepareVillage, half: /normal|metallicRoughness/ });
  if (existsSync(join(source, 'forest.glb'))) await compressModel('forest.glb');
}

async function buildPeople() {
  for (const name of ['character-a.glb', 'character-b.glb']) {
    if (existsSync(join(source, name))) await compressModel(name);
  }
}

/** 작아서 요철이 보이지 않는 마시멜로와, 촛불 그림만 쓰는 등불에서 남는 텍스처를 뺀다. */
function prepareProps(document) {
  for (const material of document.getRoot().listMaterials()) {
    const name = material.getName();
    if (name !== 'marshmallow' && name !== 'lantern-paper') continue;
    material.setNormalTexture(null).setMetallicRoughnessTexture(null).setOcclusionTexture(null).setMetallicFactor(0).setRoughnessFactor(0.9);
    if (name === 'lantern-paper') material.setBaseColorTexture(null);
  }
}

async function buildProps() {
  if (existsSync(join(source, 'activity-props.glb'))) await compressModel('activity-props.glb', { isPart: () => true, prepare: prepareProps });
}

/** 3D Builds에서 내려받은 STL 가운데 있는 것만 변환한다. */
async function buildOrnaments() {
  const files = {};
  for (const name of Object.keys(stlProps)) {
    const file = join(root, 'assets-src/3d-builds', `${name}.stl`);
    if (existsSync(file)) files[name] = await readFile(file);
  }
  if (Object.keys(files).length === 0) return;
  console.log('3d-builds');
  await save('ornaments.glb', await io.writeBinary(await convertStl(files)));
}

/** 압축하면 노드의 원점이 바뀐다. 따로 움직이는 부품은 메시를 자식 노드로 내려서 회전축을 지킨다. */
function keepPivots(document, isPart) {
  for (const node of document.getRoot().listNodes()) {
    const mesh = node.getMesh();
    if (!mesh || node.getSkin() || !isPart(node.getName())) continue;
    node.setMesh(null).addChild(document.createNode(`${node.getName()}-mesh`).setMesh(mesh));
  }
}

async function compressModel(name, { isPart = () => false, prepare, half } = {}) {
  console.log(name);
  const document = await io.read(join(source, name));
  keepPivots(document, isPart);
  await prepare?.(document);
  await document.transform(prune({ keepAttributes: true, keepLeaves: true }));
  for (const mesh of document.getRoot().listMeshes()) mesh.listPrimitives().forEach(shrinkColors);
  await compressTextures(document, half);
  await document.transform(dedup(), prune({ keepAttributes: true, keepLeaves: true }), resample(), meshopt({ encoder: MeshoptEncoder, level: 'medium' }));
  await save(name, await io.writeBinary(document));
}

/** 장식 선반의 배경으로 쓰는 나무 판자 */
async function buildShelfWood() {
  const from = join(root, 'assets-src/blender/textures/wood/wood-color.png');
  if (!existsSync(from)) return;
  const to = join(root, 'src/assets/wood.webp');
  await mkdir(join(root, 'src/assets'), { recursive: true });
  const { width, height } = await sharp(from).metadata();
  const plank = await sharp(from)
    .extract({ left: 0, top: Math.round(height * 0.3), width, height: Math.round(height * 0.26) })
    .resize({ width: 920 })
    .png()
    .toBuffer({ resolveWithObject: true });
  const stain = { create: { width: plank.info.width, height: plank.info.height, channels: 3, background: '#a8673a' } };
  await sharp(plank.data)
    .linear(1.25, -22)
    .composite([{ input: stain, blend: 'multiply' }])
    .webp({ quality: 74 })
    .toFile(to);
  console.log(`wood.webp ${Math.round((await stat(to)).size / 1024)} KB`);
}

async function buildIcon() {
  await sharp(join(root, 'public/icon.svg'), { density: 144 }).resize(180, 180).png().toFile(join(root, 'public/icon-180.png'));
}

const builders = { icon: buildIcon, wood: buildShelfWood, tree: buildTree, village: buildVillage, people: buildPeople, props: buildProps, ornaments: buildOrnaments };
const selected = process.argv.slice(2);
for (const [name, build] of Object.entries(builders)) {
  if (selected.length === 0 || selected.includes(name)) await build();
}
await writeFile(manifestFile, JSON.stringify(manifest));
