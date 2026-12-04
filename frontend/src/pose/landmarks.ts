/** BlazePose 33-landmark indices used by MediaPipe PoseLandmarker. */
export const LM = {
  nose: 0,
  leftShoulder: 11,
  rightShoulder: 12,
  leftElbow: 13,
  rightElbow: 14,
  leftWrist: 15,
  rightWrist: 16,
  leftHip: 23,
  rightHip: 24,
  leftKnee: 25,
  rightKnee: 26,
  leftAnkle: 27,
  rightAnkle: 28,
  leftHeel: 29,
  rightHeel: 30,
  leftFootIndex: 31,
  rightFootIndex: 32,
} as const

export type Joint =
  | 'shoulder'
  | 'elbow'
  | 'wrist'
  | 'hip'
  | 'knee'
  | 'ankle'
  | 'heel'
  | 'footIndex'

export type Side = 'left' | 'right'

export function jointIndex(joint: Joint, side: Side): number {
  const key = `${side}${joint[0].toUpperCase()}${joint.slice(1)}` as keyof typeof LM
  return LM[key]
}

export interface Point {
  x: number
  y: number
  z?: number
  visibility?: number
}

export type Landmarks = readonly Point[]

/** Skeleton edges to draw (body only; face landmarks are skipped). */
export const SKELETON_EDGES: ReadonlyArray<[number, number]> = [
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
  [11, 23],
  [12, 24],
  [23, 24],
  [23, 25],
  [25, 27],
  [27, 29],
  [29, 31],
  [27, 31],
  [24, 26],
  [26, 28],
  [28, 30],
  [30, 32],
  [28, 32],
]
