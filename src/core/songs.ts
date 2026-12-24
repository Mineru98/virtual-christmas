/** [음 이름, 길이(박)]. 쉼표는 음 이름 대신 '-'를 쓴다. */
export type Note = [string, number];

export interface Song {
  /** 한 박의 길이(초) */
  beat: number;
  melody: Note[];
  /** 마디마다 울리는 화음의 낮은 음 */
  bars: { length: number; chords: string[][] };
}

const notes = (text: string): Note[] =>
  text
    .trim()
    .split(/\s+/)
    .map((token) => {
      const [name, length] = token.split(':');
      return [name, Number(length)];
    });

const chords = (text: string): string[][] => text.trim().split(/\s*\|\s*/).map((bar) => bar.split(' '));

const C = 'C3 G3 E4';
const F = 'F3 C4 A3';
const G = 'G3 D4 B3';

/** 고요한 밤 거룩한 밤 (F. X. Gruber, 1818) */
export const silentNight: Song = {
  beat: 0.42,
  melody: notes(`
    G4:1.5 A4:.5 G4:1 E4:3 G4:1.5 A4:.5 G4:1 E4:3
    D5:2 D5:1 B4:3 C5:2 C5:1 G4:3
    A4:2 A4:1 C5:1.5 B4:.5 A4:1 G4:1.5 A4:.5 G4:1 E4:3
    A4:2 A4:1 C5:1.5 B4:.5 A4:1 G4:1.5 A4:.5 G4:1 E4:3
    D5:2 D5:1 F5:1.5 D5:.5 B4:1 C5:3 E5:3
    C5:1 G4:1 E4:1 G4:1.5 F4:.5 D4:1 C4:6`),
  bars: { length: 6, chords: chords(`${C} | ${C} | ${G} | ${C} | ${F} | ${C} | ${F} | ${C} | ${G} | ${C} | ${C} | ${C}`) },
};

/** 징글벨 후렴 (J. L. Pierpont, 1857) */
export const jingleBells: Song = {
  beat: 0.34,
  melody: notes(`
    E5:1 E5:1 E5:2 E5:1 E5:1 E5:2 E5:1 G5:1 C5:1.5 D5:.5 E5:4
    F5:1 F5:1 F5:1.5 F5:.5 F5:1 E5:1 E5:1 E5:.5 E5:.5 E5:1 D5:1 D5:1 E5:1 D5:2 G5:2
    E5:1 E5:1 E5:2 E5:1 E5:1 E5:2 E5:1 G5:1 C5:1.5 D5:.5 E5:4
    F5:1 F5:1 F5:1.5 F5:.5 F5:1 E5:1 E5:1 E5:.5 E5:.5 G5:1 G5:1 F5:1 D5:1 C5:4`),
  bars: {
    length: 4,
    chords: chords(
      `${C} | ${C} | ${C} | ${C} | ${F} | ${C} | ${G} | ${G} | ${C} | ${C} | ${C} | ${C} | ${F} | ${C} | ${G} | ${C}`,
    ),
  },
};

const SEMITONES: Record<string, number> = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };

export function frequency(name: string): number {
  const octave = Number(name.at(-1));
  return 440 * 2 ** ((SEMITONES[name[0]] - 9) / 12 + octave - 4);
}
