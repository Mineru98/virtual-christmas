import { describe, expect, it } from 'vitest';
import { frequency, jingleBells, silentNight } from '../src/core/songs';

describe('오르골 악보', () => {
  it.each([
    ['고요한 밤', silentNight],
    ['징글벨', jingleBells],
  ])('%s의 선율 길이가 반주 마디 수와 맞는다', (_, song) => {
    const melody = song.melody.reduce((sum, [, length]) => sum + length, 0);
    expect(melody).toBe(song.bars.length * song.bars.chords.length);
  });

  it('음 이름을 주파수로 바꾼다', () => {
    expect(frequency('A4')).toBeCloseTo(440);
    expect(frequency('C5')).toBeCloseTo(523.25, 1);
  });
});
