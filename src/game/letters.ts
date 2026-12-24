import { AdditiveBlending, BoxGeometry, Group, Mesh, MeshBasicMaterial, MeshStandardMaterial, PlaneGeometry, TorusGeometry, Vector3, type Object3D } from 'three';
import { letterReader, letterWriter } from '../ui/sheets';
import { createContactShadow } from '../world/contact-shadow';
import { flatDistance, type Activity, type Prompt, type Stage } from './activity';

const REACH = 1.9;

/** 3D Builds에서 만든 상자가 없을 때 쓰는 기본 선물 상자 */
function fallbackBox(): { box: Object3D; lid: Object3D } {
  const paper = new MeshStandardMaterial({ color: '#9f2430', roughness: 0.55 });
  const ribbon = new MeshStandardMaterial({ color: '#e0b25a', roughness: 0.35, metalness: 0.35 });
  const box = new Group();
  box.add(new Mesh(new BoxGeometry(0.56, 0.42, 0.56).translate(0, 0.21, 0), paper));
  box.add(new Mesh(new BoxGeometry(0.09, 0.425, 0.57).translate(0, 0.21, 0), ribbon), new Mesh(new BoxGeometry(0.57, 0.425, 0.09).translate(0, 0.21, 0), ribbon));
  const lid = new Group();
  lid.add(new Mesh(new BoxGeometry(0.61, 0.11, 0.61).translate(0, 0.055, 0), paper));
  lid.add(new Mesh(new BoxGeometry(0.095, 0.115, 0.62).translate(0, 0.055, 0), ribbon), new Mesh(new BoxGeometry(0.62, 0.115, 0.095).translate(0, 0.055, 0), ribbon));
  for (const side of [-1, 1]) {
    const loop = new Mesh(new TorusGeometry(0.075, 0.02, 8, 18).scale(1, 0.72, 1.5), ribbon);
    loop.position.set(side * 0.085, 0.155, 0);
    loop.rotation.z = side * 0.55;
    lid.add(loop);
  }
  lid.position.y = 0.4;
  return { box, lid };
}

/** 편지를 써서 트리 아래 선물 상자로 보낸다. 상대는 상자를 열어 읽는다. */
export class Letters implements Activity {
  private readonly lid: Object3D;
  private readonly glow: Mesh<PlaneGeometry, MeshBasicMaterial>;
  private readonly restY: number;
  private open = 0;
  private opening = false;
  private unread: boolean;
  private draft = '';

  constructor(private readonly stage: Stage) {
    const { box, lid } = stage.world.giftBox() ?? fallbackBox();
    this.lid = lid;
    this.restY = lid.position.y;
    const group = new Group();
    group.position.copy(stage.world.spots.gift);
    group.rotation.y = 0.28;
    this.glow = new Mesh(new PlaneGeometry(1.7, 1.7), new MeshBasicMaterial({ color: '#ffb65a', transparent: true, blending: AdditiveBlending, depthWrite: false, opacity: 0 }));
    this.glow.material.onBeforeCompile = (shader) => {
      shader.vertexShader = shader.vertexShader.replace('#include <common>', '#include <common>\nvarying vec2 vSpot;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvSpot = position.xy;');
      shader.fragmentShader = shader.fragmentShader
        .replace('#include <common>', '#include <common>\nvarying vec2 vSpot;')
        .replace('#include <opaque_fragment>', 'diffuseColor.a *= pow(max(1.0 - length(vSpot) / 0.85, 0.0), 2.2);\n#include <opaque_fragment>');
    };
    this.glow.position.y = 0.45;
    this.glow.onBeforeRender = (_renderer, _scene, camera) => this.glow.quaternion.copy(group.quaternion).invert().multiply(camera.quaternion);
    group.add(createContactShadow(1.5, 1.5, 0.95), box, lid, this.glow);
    stage.world.group.add(group);
    this.unread = stage.sync.firstUnread >= 0;
    stage.sync.events.on('letters', () => {
      this.unread = true;
      stage.sound.sparkle();
      stage.say(`${stage.partnerName} 님의 편지가 트리 아래 선물 상자에 도착했습니다.`);
    });
  }

  prompts(player: Vector3): Prompt[] {
    const spot = this.stage.world.spots.gift;
    const distance = flatDistance(player, spot);
    if (distance > REACH || this.opening || this.stage.sync.letters.length === 0) return [];
    return [{ label: this.unread ? '선물 열기' : '편지 다시 읽기', at: spot.clone().add(new Vector3(0, 1.15, 0)), distance: distance - 1.5, act: () => this.read() }];
  }

  private read(): void {
    if (this.opening) return;
    this.opening = true;
    this.stage.me.playOnce('reach');
    this.stage.sound.sparkle();
    window.setTimeout(() => this.show(), 750);
  }

  /** 읽지 않은 편지부터 펼친다. 상자가 열리는 사이에 다른 화면으로 갔으면 상자를 다시 닫는다. */
  private show(): void {
    const { sync, partnerName } = this.stage;
    const { letters, firstUnread } = sync;
    const opened = this.stage.open((close) => {
      const done = () => {
        close();
        this.opening = false;
        this.unread = sync.firstUnread >= 0;
      };
      return letterReader({
        name: partnerName,
        letters,
        start: firstUnread >= 0 ? firstUnread : letters.length - 1,
        onShow: (letter) => sync.markRead(letter),
        onReply: () => {
          done();
          this.write();
        },
        onClose: done,
      });
    });
    if (!opened) this.opening = false;
  }

  write(): void {
    this.stage.open((close) =>
      letterWriter(
        this.stage.partnerName,
        this.draft,
        (text) => {
          this.draft = '';
          close();
          this.stage.sync.writeLetter(text);
          this.stage.sound.ornament();
          this.stage.say(this.stage.partner ? '편지를 선물 상자에 넣었습니다.' : '편지를 선물 상자에 넣었습니다. 상대가 들어오면 전달됩니다.');
        },
        (draft) => {
          this.draft = draft;
          close();
        },
      ),
    );
  }

  update(dt: number, time: number): void {
    this.open += ((this.opening ? 1 : 0) - this.open) * (1 - Math.exp(-5 * dt));
    this.lid.position.y = this.restY + this.open * 0.34;
    this.lid.rotation.z = this.open * 0.42;
    this.glow.material.opacity = this.open * 0.85 + (this.unread ? 0.38 + 0.16 * Math.sin(time * 2.6) : 0);
    this.glow.visible = this.glow.material.opacity > 0.01;
  }
}
