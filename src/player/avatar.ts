import {
  AnimationMixer,
  Bone,
  Group,
  LoopOnce,
  Mesh,
  Quaternion,
  Vector3,
  type AnimationAction,
  type AnimationClip,
  type Object3D,
} from 'three';
import type { GLTF } from 'three/addons/loaders/GLTFLoader.js';
import { MOVING_LAYER } from '../core/engine';
import { createContactShadow } from '../world/contact-shadow';

export const clipNames = [
  'idle',
  'walk',
  'run',
  'skate',
  'sit',
  'heart-left',
  'heart-right',
  'roll',
  'roast',
  'wave',
  'throw',
  'reach',
  'pull',
  'push',
  'cheer',
  'release',
] as const;

export type ClipName = (typeof clipNames)[number];

export type Side = 'left' | 'right';

/** 이동 속도 1배로 재생할 때의 속도(m/s) */
const clipSpeed: Partial<Record<ClipName, number>> = { walk: 1.5, run: 3.6, roll: 1, skate: 4 };

const FADE = 0.22;

/** 웃는 얼굴로 하는 동작 */
const happyClips = new Set<ClipName | null>(['heart-left', 'heart-right', 'wave', 'cheer']);

/** 캐릭터 모델 하나와 그 동작을 관리한다. */
export class Avatar {
  readonly group = new Group();
  private readonly mixer: AnimationMixer;
  private readonly actions = new Map<ClipName, AnimationAction>();
  private readonly holdPose: Record<Side, Map<Bone, Quaternion>> = { left: new Map(), right: new Map() };
  private readonly holdWeight: Record<Side, number> = { left: 0, right: 0 };
  private readonly bones = new Map<string, Object3D>();
  private readonly face: Mesh[] = [];
  private base: ClipName = 'idle';
  private once: ClipName | null = null;
  private blinkAt = 2;
  private smile = 0;
  private time = 0;
  holding: Side | null = null;

  constructor(gltf: Pick<GLTF, 'scene' | 'animations'>) {
    this.group.add(gltf.scene, createContactShadow(0.92, 0.68));
    this.mixer = new AnimationMixer(gltf.scene);
    this.group.traverse((node) => node.layers.set(MOVING_LAYER));
    gltf.scene.traverse((node) => {
      if (node instanceof Bone || node.name.startsWith('hand-')) this.bones.set(node.name, node);
      if (!(node instanceof Mesh)) return;
      node.frustumCulled = false;
      if (node.morphTargetDictionary) this.face.push(node);
    });
    for (const clip of gltf.animations) this.register(clip);
    this.mixer.addEventListener('finished', () => this.finishOnce());
    this.actions.get('idle')?.play();
  }

  private register(clip: AnimationClip): void {
    if (clip.name === 'hold-left' || clip.name === 'hold-right') {
      this.readHoldPose(clip, clip.name === 'hold-left' ? 'left' : 'right');
      return;
    }
    const name = clipNames.find((candidate) => candidate === clip.name);
    if (!name) return;
    const action = this.mixer.clipAction(clip);
    if (clipNames.indexOf(name) >= clipNames.indexOf('wave')) {
      action.setLoop(LoopOnce, 1);
      action.clampWhenFinished = true;
    }
    this.actions.set(name, action);
  }

  /** 손잡기 자세에서 그쪽 팔의 회전만 가져온다. */
  private readHoldPose(clip: AnimationClip, side: Side): void {
    const suffix = side === 'left' ? '-l' : '-r';
    for (const track of clip.tracks) {
      const match = /^(.+)\.quaternion$/.exec(track.name);
      const bone = match ? this.bones.get(match[1]) : undefined;
      if (bone instanceof Bone && bone.name.endsWith(suffix) && /arm|hand|shoulder/.test(bone.name)) {
        this.holdPose[side].set(bone, new Quaternion().fromArray(track.values as unknown as number[], 0));
      }
    }
  }

  get clip(): ClipName {
    return this.base;
  }

  /** 반복 동작을 바꾼다. speed는 이동 속도(m/s)이며 걸음 속도를 맞추는 데 사용한다. */
  setBase(name: ClipName, speed = 0): void {
    const action = this.actions.get(name);
    const natural = clipSpeed[name];
    if (action) action.timeScale = natural && speed > 0 ? Math.max(0.55, Math.min(1.7, speed / natural)) : 1;
    if (name === this.base) return;
    const previous = this.actions.get(this.base);
    this.base = name;
    if (this.once) return;
    this.swap(previous, action, FADE);
  }

  /** 한 번 재생하고 원래 동작으로 돌아간다. */
  playOnce(name: ClipName): void {
    const action = this.actions.get(name);
    if (!action) return;
    const previous = this.actions.get(this.once ?? this.base);
    this.once = name;
    action.reset();
    this.swap(previous === action ? undefined : previous, action, 0.12);
  }

  private finishOnce(): void {
    if (!this.once) return;
    const done = this.actions.get(this.once);
    this.once = null;
    this.swap(done, this.actions.get(this.base), FADE);
  }

  private swap(from: AnimationAction | undefined, to: AnimationAction | undefined, seconds: number): void {
    if (!to) return;
    to.enabled = true;
    to.setEffectiveWeight(1);
    if (!to.isRunning()) to.play();
    if (from && from !== to) to.crossFadeFrom(from, seconds, false);
  }

  attach(object: Object3D, side: Side): void {
    (this.bones.get(side === 'left' ? 'hand-l' : 'hand-r') ?? this.group).add(object);
  }

  /** 손에 든 막대(+Y로 뻗은 물건)가 손목의 회전과 관계없이 앞쪽을 향하게 한다. lift는 위로 드는 각도이다. */
  pointForward(held: Object3D, lift: number): void {
    if (!held.parent) return;
    const hand = held.parent.getWorldQuaternion(new Quaternion()).invert();
    const forward = new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), Math.PI / 2 - lift);
    held.quaternion.copy(hand).multiply(this.group.quaternion).multiply(forward);
  }

  handPosition(side: Side, target: Vector3): Vector3 {
    const bone = this.bones.get(side === 'left' ? 'hand-l' : 'hand-r');
    if (bone) return bone.getWorldPosition(target);
    return target.set(side === 'left' ? 0.36 : -0.36, 0.75, 0.1).applyMatrix4(this.group.matrixWorld);
  }

  update(dt: number): void {
    this.time += dt;
    this.mixer.update(dt);
    for (const side of ['left', 'right'] as const) {
      const target = this.holding === side ? 1 : 0;
      this.holdWeight[side] += (target - this.holdWeight[side]) * (1 - Math.exp(-7 * dt));
      if (this.holdWeight[side] < 0.01) continue;
      for (const [bone, rotation] of this.holdPose[side]) bone.quaternion.slerp(rotation, this.holdWeight[side]);
    }
    this.blink();
    this.updateSmile(dt);
  }

  private blink(): void {
    if (this.time > this.blinkAt + 0.16) this.blinkAt = this.time + 1.8 + Math.random() * 3.4;
    const closed = this.time > this.blinkAt ? Math.sin(((this.time - this.blinkAt) / 0.16) * Math.PI) : 0;
    this.setFace('blink', Math.max(0, closed));
  }

  /** 손을 잡고 있거나 즐거운 동작을 할 때 웃는다. */
  private updateSmile(dt: number): void {
    const happy = this.holding !== null || happyClips.has(this.base) || happyClips.has(this.once);
    this.smile += ((happy ? 1 : 0) - this.smile) * (1 - Math.exp(-6 * dt));
    this.setFace('smile', this.smile);
  }

  private setFace(name: 'blink' | 'smile', value: number): void {
    for (const mesh of this.face) {
      const index = mesh.morphTargetDictionary?.[name];
      if (index !== undefined && mesh.morphTargetInfluences) mesh.morphTargetInfluences[index] = value;
    }
  }
}
