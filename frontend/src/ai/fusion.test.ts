import { describe, expect, it } from 'vitest'
import { fuseFaults } from './fusion'
import { normalizeWindow } from './poseSchema'

describe('fuseFaults', () => {
  it('shadow mode never changes what the rules decided', () => {
    expect(fuseFaults('shadow', ['knee_bent'], { trunk_lean: 0.99 })).toEqual(['knee_bent'])
  })
  it('active mode adds only confident extra faults', () => {
    expect(fuseFaults('active', [], { trunk_lean: 0.9, too_deep: 0.6 })).toEqual(['trunk_lean'])
  })
})

describe('normalizeWindow', () => {
  const frame = (dx: number, s: number) =>
    Array.from({ length: 33 }, (_, i) => ({ x: dx + (i % 5) * 0.01 * s, y: 0.3 + i * 0.01 * s, z: 0, visibility: 0.9 }))
  it('is translation and scale invariant', () => {
    const j = [11, 12, 23, 24, 25]
    const a = normalizeWindow([frame(0.2, 1), frame(0.2, 1)], 1, j)
    const b = normalizeWindow([frame(0.5, 2), frame(0.5, 2)], 1, j)
    a.forEach((v, i) => i % 4 !== 3 && expect(v).toBeCloseTo(b[i] as number, 3))
  })
})

import fixture from './fixtures/normalize.json'

describe('python parity', () => {
  it('normalizeWindow matches ml.data.normalize.normalize_window', () => {
    const got = normalizeWindow(fixture.frames, fixture.aspect, fixture.joints)
    expect(got.length).toBe(fixture.expected.length)
    let maxDiff = 0
    got.forEach((v, i) => (maxDiff = Math.max(maxDiff, Math.abs(v - fixture.expected[i]))))
    expect(maxDiff).toBeLessThan(1e-4)
  })
})
