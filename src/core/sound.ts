import { frequency, jingleBells, silentNight, type Song } from './songs';

type Surface = 'snow' | 'ice';

const LOOKAHEAD = 0.6;
const PAUSE_BETWEEN_SONGS = 9;
/** 모든 소리가 겹쳐도 최댓값이 1을 넘지 않는 음량 */
const VOLUME = 1.3;

/** 모든 소리를 WebAudio로 합성한다. 음원 파일을 내려받지 않는다. */
export class Sound {
  private context: AudioContext | null = null;
  private master!: GainNode;
  private music!: GainNode;
  private room!: GainNode;
  private noise!: AudioBuffer;
  private fireGain!: GainNode;
  private timer = 0;
  private isMuted = false;
  private skateGain!: GainNode;

  /** 모바일 브라우저는 사용자가 화면을 누른 뒤에만 소리를 허용한다. */
  unlock(): void {
    if (this.context) {
      void this.context.resume();
      return;
    }
    const context = new AudioContext({ latencyHint: 'interactive' });
    this.context = context;
    this.master = this.gain(this.isMuted ? 0 : VOLUME, context.destination);

    const reverb = context.createConvolver();
    reverb.buffer = this.impulse(2.6);
    reverb.connect(this.gain(0.5, this.master));
    this.room = this.gain(1, reverb);
    this.music = this.gain(0.6, this.master);
    this.music.connect(this.gain(0.7, this.room));

    this.noise = this.whiteNoise(2);
    this.startWind();
    this.fireGain = this.startFire();
    this.skateGain = this.startSkate();
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) void context.suspend();
      else void context.resume();
    });
    this.playSongs();
  }

  get muted(): boolean {
    return this.isMuted;
  }

  set muted(value: boolean) {
    this.isMuted = value;
    if (this.context) this.master.gain.setTargetAtTime(value ? 0 : VOLUME, this.context.currentTime, 0.08);
  }

  footstep(surface: Surface, strength: number): void {
    if (surface === 'ice') return;
    const context = this.context;
    if (!context) return;
    const now = context.currentTime;
    // 눈이 눌리는 소리: 짧은 잡음 두 번
    for (const [delay, level] of [[0, 1], [0.055, 0.6]] as const) {
      const pitch = 1500 + Math.random() * 900;
      this.burst(now + delay, 0.075, pitch, 0.9, 0.1 * strength * level);
    }
  }

  setSkating(speed: number): void {
    if (this.context) this.skateGain.gain.setTargetAtTime(Math.min(0.09, speed * 0.02), this.context.currentTime, 0.12);
  }

  setFire(closeness: number): void {
    if (this.context) this.fireGain.gain.setTargetAtTime(closeness * 0.5, this.context.currentTime, 0.3);
  }

  ornament(): void {
    [1568, 2093, 2637].forEach((pitch, i) => this.chime(pitch * (0.99 + Math.random() * 0.02), 0.07, 1.3, i * 0.05));
  }

  sparkle(): void {
    [1047, 1319, 1568, 2093, 2637, 3136].forEach((pitch, i) => this.chime(pitch, 0.07, 1.8, i * 0.08));
  }

  click(): void {
    if (this.context) this.burst(this.context.currentTime, 0.05, 420, 2.5, 0.5);
  }

  whoosh(): void {
    if (this.context) this.burst(this.context.currentTime, 0.22, 950, 0.8, 0.13);
  }

  splat(near: number): void {
    if (this.context) this.burst(this.context.currentTime, 0.16, 640, 0.6, 0.5 * near);
  }

  /** 종탑의 종. 배음마다 줄어드는 속도가 다르다. */
  bell(near: number): void {
    const base = 311;
    const partials: [number, number, number][] = [
      [0.5, 0.35, 5.5],
      [1, 0.5, 4.2],
      [1.19, 0.28, 3.4],
      [1.5, 0.2, 2.6],
      [2, 0.3, 2.2],
      [2.74, 0.14, 1.4],
      [3.76, 0.08, 0.9],
    ];
    for (const [ratio, level, decay] of partials) this.chime(base * ratio, level * 0.3 * near, decay, 0);
  }

  private gain(value: number, target: AudioNode): GainNode {
    const node = (this.context as AudioContext).createGain();
    node.gain.value = value;
    node.connect(target);
    return node;
  }

  private chime(pitch: number, level: number, decay: number, delay: number, output: AudioNode = this.master): void {
    const context = this.context;
    if (!context || context.state !== 'running') return;
    const start = context.currentTime + delay;
    const envelope = this.gain(0, output);
    envelope.connect(this.room);
    envelope.gain.setValueAtTime(0, start);
    envelope.gain.linearRampToValueAtTime(level, start + 0.004);
    envelope.gain.exponentialRampToValueAtTime(0.0001, start + decay);
    const tone = context.createOscillator();
    tone.frequency.value = pitch;
    tone.connect(envelope);
    tone.start(start);
    tone.stop(start + decay);
    tone.onended = () => envelope.disconnect();
  }

  private burst(start: number, length: number, pitch: number, q: number, level: number): void {
    const context = this.context as AudioContext;
    if (context.state !== 'running') return;
    const source = context.createBufferSource();
    source.buffer = this.noise;
    const filter = context.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.value = pitch;
    filter.Q.value = q;
    const envelope = this.gain(0, this.master);
    envelope.gain.setValueAtTime(0, start);
    envelope.gain.linearRampToValueAtTime(level, start + length * 0.15);
    envelope.gain.exponentialRampToValueAtTime(0.0001, start + length);
    source.connect(filter).connect(envelope);
    source.start(start, Math.random() * 1.5, length + 0.02);
    source.onended = () => envelope.disconnect();
  }

  private playSongs(): void {
    const context = this.context as AudioContext;
    const songs = [silentNight, jingleBells];
    let song = 0;
    let index = 0;
    let bar = 0;
    let next = context.currentTime + 1.2;
    let barAt = next;
    const step = () => {
      const current: Song = songs[song % songs.length];
      while (next < context.currentTime + LOOKAHEAD) {
        const [name, length] = current.melody[index];
        this.musicBox(frequency(name) * 2, next, 0.5);
        next += length * current.beat;
        while (barAt < next - 1e-3 && bar < current.bars.chords.length) {
          current.bars.chords[bar].forEach((tone, i) => this.musicBox(frequency(tone) * 2, barAt + i * current.beat, 0.2));
          barAt += current.bars.length * current.beat;
          bar++;
        }
        if (++index === current.melody.length) {
          song++;
          index = 0;
          bar = 0;
          next += PAUSE_BETWEEN_SONGS;
          barAt = next;
        }
      }
    };
    step();
    window.clearInterval(this.timer);
    this.timer = window.setInterval(step, 200);
  }

  private musicBox(pitch: number, start: number, level: number): void {
    const delay = Math.max(0, start - (this.context as AudioContext).currentTime);
    this.chime(pitch, 0.3 * level, 1.9, delay, this.music);
    this.chime(pitch * 3.01, 0.07 * level, 0.7, delay, this.music);
    this.chime(pitch * 5.4, 0.025 * level, 0.25, delay, this.music);
  }

  private loop(filterType: BiquadFilterType, pitch: number, level: number): { gain: GainNode; filter: BiquadFilterNode } {
    const context = this.context as AudioContext;
    const source = context.createBufferSource();
    source.buffer = this.noise;
    source.loop = true;
    const filter = context.createBiquadFilter();
    filter.type = filterType;
    filter.frequency.value = pitch;
    const gain = this.gain(level, this.master);
    source.connect(filter).connect(gain);
    source.start();
    return { gain, filter };
  }

  private startWind(): void {
    const context = this.context as AudioContext;
    const { gain, filter } = this.loop('lowpass', 420, 0.05);
    const slow = context.createOscillator();
    slow.frequency.value = 0.07;
    const depth = context.createGain();
    depth.gain.value = 190;
    slow.connect(depth).connect(filter.frequency);
    const swell = context.createGain();
    swell.gain.value = 0.022;
    slow.connect(swell).connect(gain.gain);
    slow.start();
  }

  private startSkate(): GainNode {
    return this.loop('bandpass', 3200, 0).gain;
  }

  /** 장작 타는 소리: 낮은 잡음에 불규칙한 튀는 소리를 섞는다. */
  private startFire(): GainNode {
    const context = this.context as AudioContext;
    const length = context.sampleRate * 4;
    const buffer = context.createBuffer(1, length, context.sampleRate);
    const data = buffer.getChannelData(0);
    let low = 0;
    for (let i = 0; i < length; i++) {
      low += ((Math.random() * 2 - 1) * 0.12 - low) * 0.05;
      data[i] = low * 3;
    }
    for (let k = 0; k < 46; k++) {
      const at = Math.floor(Math.random() * (length - 1200));
      const strength = Math.random() ** 2 * 0.9;
      for (let i = 0; i < 700; i++) data[at + i] += (Math.random() * 2 - 1) * strength * Math.exp(-i / 90);
    }
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.loop = true;
    const gain = this.gain(0, this.master);
    source.connect(gain);
    source.start();
    return gain;
  }

  private whiteNoise(seconds: number): AudioBuffer {
    const context = this.context as AudioContext;
    const buffer = context.createBuffer(1, context.sampleRate * seconds, context.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < data.length; i++) data[i] = Math.random() * 2 - 1;
    return buffer;
  }

  private impulse(seconds: number): AudioBuffer {
    const context = this.context as AudioContext;
    const length = Math.floor(context.sampleRate * seconds);
    const buffer = context.createBuffer(2, length, context.sampleRate);
    for (let channel = 0; channel < 2; channel++) {
      const data = buffer.getChannelData(channel);
      for (let i = 0; i < length; i++) data[i] = (Math.random() * 2 - 1) * (1 - i / length) ** 3.2;
    }
    return buffer;
  }
}
