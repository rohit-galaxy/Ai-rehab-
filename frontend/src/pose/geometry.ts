import { jointIndex, type Joint, type Landmarks, type Point, type Side } from './landmarks'

/**
 * Angle at vertex `b` formed by points a-b-c, in degrees (0..180).
 * `aspect` = frame width / height; MediaPipe coordinates are normalised per
 * axis, so x must be rescaled or angles are distorted on non-square frames.
 */
export function angleAt(a: Point, b: Point, c: Point, aspect = 1): number {
  const v1x = (a.x - b.x) * aspect
  const v1y = a.y - b.y
  const v2x = (c.x - b.x) * aspect
  const v2y = c.y - b.y
  const dot = v1x * v2x + v1y * v2y
  const mag = Math.hypot(v1x, v1y) * Math.hypot(v2x, v2y)
  if (mag === 0) return 0
  const cos = Math.min(1, Math.max(-1, dot / mag))
  return (Math.acos(cos) * 180) / Math.PI
}

/** Angle of segment a->b from vertical (0 = pointing straight down), degrees. */
export function angleFromVertical(a: Point, b: Point, aspect = 1): number {
  const dx = (b.x - a.x) * aspect
  const dy = b.y - a.y
  return (Math.abs(Math.atan2(dx, dy)) * 180) / Math.PI
}

export function avgVisibility(lms: Landmarks, indices: readonly number[]): number {
  if (indices.length === 0) return 0
  let sum = 0
  for (const i of indices) sum += lms[i]?.visibility ?? 0
  return sum / indices.length
}

/** Picks the body side facing the camera (higher landmark visibility). */
export function pickSide(lms: Landmarks, joints: readonly Joint[]): Side {
  const left = avgVisibility(lms, joints.map((j) => jointIndex(j, 'left')))
  const right = avgVisibility(lms, joints.map((j) => jointIndex(j, 'right')))
  return left >= right ? 'left' : 'right'
}

export function jointAngle(
  lms: Landmarks,
  joints: readonly [Joint, Joint, Joint],
  side: Side,
  aspect = 1,
): number {
  const [a, b, c] = joints.map((j) => lms[jointIndex(j, side)])
  return angleAt(a, b, c, aspect)
}

/** Fixed-window moving average to damp landmark jitter. */
export class MovingAverage {
  private buf: number[] = []
  private readonly size: number

  constructor(size = 5) {
    this.size = size
  }

  push(v: number): number {
    this.buf.push(v)
    if (this.buf.length > this.size) this.buf.shift()
    return this.value
  }

  get value(): number {
    if (this.buf.length === 0) return NaN
    return this.buf.reduce((s, x) => s + x, 0) / this.buf.length
  }

  reset(): void {
    this.buf = []
  }
}
