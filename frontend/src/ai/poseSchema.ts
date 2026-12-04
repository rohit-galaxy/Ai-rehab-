/** Mirror of ml/schema.py + ml/data/normalize.py `normalize_window`. Keep in lockstep (feature version pose_v2). */
import type { Point } from '../pose/landmarks'

export const FEATURE_VERSION = 'pose_v2'
export const N_CHANNELS = 4

export interface ModelMeta {
  feature_version: string
  window: number
  stride: number
  body_joints: number[]
  exercises: string[]
  phases: string[]
  faults: string[]
  temperature: number
  backbone: string
}

const L_HIP = 23
const R_HIP = 24
const L_SHOULDER = 11
const R_SHOULDER = 12
const MIN_TORSO = 1e-3

function median(values: number[]): number {
  const s = [...values].sort((a, b) => a - b)
  const m = s.length >> 1
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2
}

/** frames: T x 33 landmarks -> flat Float32Array (T * J * 4), hip-centred, torso-scaled. */
export function normalizeWindow(frames: ReadonlyArray<ReadonlyArray<Point>>, aspect: number, joints: number[]): Float32Array {
  const t = frames.length
  const hips: [number, number, number][] = []
  const torso: number[] = []
  for (const f of frames) {
    const hip: [number, number, number] = [
      ((f[L_HIP].x + f[R_HIP].x) / 2) * aspect,
      (f[L_HIP].y + f[R_HIP].y) / 2,
      ((f[L_HIP].z ?? 0) + (f[R_HIP].z ?? 0)) / 2,
    ]
    const sx = ((f[L_SHOULDER].x + f[R_SHOULDER].x) / 2) * aspect
    const sy = (f[L_SHOULDER].y + f[R_SHOULDER].y) / 2
    hips.push(hip)
    torso.push(Math.hypot(sx - hip[0], sy - hip[1]))
  }
  const scale = Math.max(median(torso), MIN_TORSO)
  const out = new Float32Array(t * joints.length * N_CHANNELS)
  let o = 0
  for (let i = 0; i < t; i++) {
    for (const j of joints) {
      const p = frames[i][j]
      out[o++] = (p.x * aspect - hips[i][0]) / scale
      out[o++] = (p.y - hips[i][1]) / scale
      out[o++] = ((p.z ?? 0) - hips[i][2]) / scale
      out[o++] = p.visibility ?? 0
    }
  }
  return out
}
