import { Group, Mesh, Vector3, type BufferGeometry, type Object3D } from 'three';
import type { Assets } from '../core/assets';
import { MOVING_LAYER, type Engine } from '../core/engine';
import { createFire, createMotes, createSmoke, Hearts, SnowBursts, SnowMarks } from './effects';
import { bakeEnvironment, DynamicLights } from './environment';
import { lighting } from './lighting';
import { AnchorDots, OrnamentSet, ornamentKinds, type OrnamentShapes } from './ornaments';
import { createSky } from './sky';
import { createSnowfall } from './snowfall';
import type { Terrain } from './terrain';
import { Tree, type TreeAnchors } from './tree';
import { loadVillage, type Village } from './village';

const spotNames = ['spawn-a', 'spawn-b', 'gift', 'photo', 'bell', 'switch-left', 'switch-right', 'snowman', 'lantern'] as const;

export type SpotName = (typeof spotNames)[number];

const seatNames = ['seat-01', 'seat-02', 'seat-03', 'seat-04'] as const;

export class World {
  readonly group = new Group();
  readonly terrain: Terrain;
  readonly spots: Record<SpotName, Vector3>;
  readonly seats: Vector3[];
  readonly bursts: SnowBursts;
  readonly hearts: Hearts;
  readonly prints = new SnowMarks('foot', 220);
  readonly grooves = new SnowMarks('groove', 180);
  private readonly lights: DynamicLights;
  private readonly props = new Map<string, Object3D>();
  /** 빙판에 비친 풍경을 찍을 때의 불빛 상태 */
  private reflected = '';

  private constructor(
    readonly tree: Tree,
    readonly ornaments: OrnamentSet,
    readonly dots: AnchorDots,
    private readonly village: Village,
    private readonly engine: Engine,
  ) {
    const pointScale = () => engine.pointScale;
    const { terrain } = village;
    this.terrain = terrain;
    this.bursts = new SnowBursts(pointScale);
    this.hearts = new Hearts(pointScale);
    this.lights = new DynamicLights(village.lamps);

    const find = (name: string): Vector3 => {
      const spot = village.spots.get(name);
      if (!spot) throw new Error(`마을 모델에 spot-${name}이(가) 없습니다`);
      return spot;
    };
    this.spots = Object.fromEntries(spotNames.map((name) => [name, find(name)])) as Record<SpotName, Vector3>;
    this.seats = seatNames.map(find);
    lighting.uFirePos.value.copy(village.fire).setY(village.fire.y + 0.3);

    engine.scene.environment = bakeEnvironment(engine.renderer);
    engine.scene.environmentIntensity = 0.9;
    const { bell, snowman, lantern, 'switch-left': left, 'switch-right': right } = this.spots;
    const motes = createMotes([bell, left, right, snowman, lantern], pointScale);
    const snowfall = createSnowfall(engine.quality.snowflakes, pointScale);
    for (const moving of [snowfall, motes, dots.points, this.bursts.points, this.hearts.points, this.grooves.mesh, this.prints.mesh]) moving.layers.set(MOVING_LAYER);
    this.group.add(
      village.group,
      tree.group,
      ornaments.group,
      dots.points,
      this.bursts.points,
      this.hearts.points,
      this.grooves.mesh,
      this.prints.mesh,
      this.lights.group,
      createSky(pointScale),
      snowfall,
      motes,
      createFire(village.fire, pointScale),
      createSmoke(village.chimneys),
    );
    engine.scene.add(this.group);
  }

  static async load(engine: Engine, assets: Assets): Promise<World> {
    const pointScale = () => engine.pointScale;
    const optional = (file: string) => (assets.has(file) ? assets.model(file) : null);
    const [treeModel, anchors, village, ornaments, props] = await Promise.all([
      assets.model('tree.glb'),
      assets.json<TreeAnchors>('tree.json'),
      loadVillage(assets, pointScale),
      optional('ornaments.glb'),
      assets.model('activity-props.glb'),
    ]);
    const shape = (name: string): BufferGeometry | undefined => {
      const node = ornaments?.scene.getObjectByName(name);
      return node instanceof Mesh ? node.geometry : undefined;
    };
    const shapes = Object.fromEntries(ornamentKinds.map((kind) => [kind, shape(kind)])) as OrnamentShapes;
    const world = new World(
      new Tree(treeModel, anchors, engine.quality, pointScale, shape('star')),
      new OrnamentSet(anchors.ornaments, shapes),
      new AnchorDots(anchors.ornaments, pointScale),
      village,
      engine,
    );
    for (const model of [ornaments, props]) for (const node of model?.scene.children ?? []) world.props.set(node.name, node);
    return world;
  }

  /** 종, 스위치처럼 따로 움직이는 마을의 부품 */
  part(name: string): Object3D | undefined {
    return this.village.parts.get(name);
  }

  /** 활동 소품을 복제해서 원점에 놓는다. */
  prop(name: string): Object3D {
    const source = this.props.get(name);
    if (!source) throw new Error(`${name} 소품이 모델에 없습니다`);
    const copy = source.clone();
    copy.position.set(0, 0, 0);
    return new Group().add(copy);
  }

  /** 3D Builds에서 만든 선물 상자. 뚜껑은 닫힌 높이에 놓는다. 받은 파일이 없으면 null이다. */
  giftBox(): { box: Object3D; lid: Object3D } | null {
    if (!this.props.has('gift-box') || !this.props.has('gift-lid')) return null;
    const box = this.prop('gift-box');
    const lid = this.prop('gift-lid');
    lid.position.y = this.props.get('gift-lid')?.position.y ?? 0;
    return { box, lid };
  }

  update(dt: number, time: number, camera: Vector3, focus: Vector3): void {
    lighting.uTime.value = time;
    this.tree.update(dt, time, camera);
    this.ornaments.update(dt);
    this.lights.update(time, focus, camera);
    this.reflect();
  }

  /** 트리의 불빛이 바뀌고 나면 빙판에 비친 풍경을 한 번만 새로 찍는다. */
  private reflect(): void {
    const state = `${this.tree.isLit} ${this.tree.mode}`;
    if (!this.tree.settled || state === this.reflected) return;
    this.reflected = state;
    this.village.ice.refresh(this.engine);
  }
}
