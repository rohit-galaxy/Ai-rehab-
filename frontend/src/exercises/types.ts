import type { Joint, Landmarks, Side } from '../pose/landmarks'
import type { CueId } from '../audio/cues'

export type Region = 'knee' | 'shoulder' | 'hip' | 'back'
export type CameraView = 'side' | 'front'

/** Either a 3-joint angle (vertex in the middle) or a segment's angle from vertical. */
export type AngleSpec =
  | { kind: 'joint'; joints: [Joint, Joint, Joint] }
  | { kind: 'vertical'; from: Joint; to: Joint }

export type Angles = Record<string, number>

export type Phase = 'waiting' | 'rest' | 'moving' | 'hold' | 'returning'

export interface RuleContext {
  lms: Landmarks
  side: Side
  aspect: number
  phase: Phase
}

export interface FormRule {
  id: string
  /** Returns true when the form is WRONG. */
  fault: (a: Angles, ctx: RuleContext) => boolean
  cue: CueId
  /** Joints to highlight in red when this rule fails. */
  joints: Joint[]
  /** Only evaluate in these phases; defaults to every phase except waiting/rest. */
  phases?: Phase[]
}

export interface RepSpec {
  /** Name of the angle (key of `angles`) that drives rep counting. */
  angle: string
  /** Angle at the resting position. */
  start: number
  /** Angle the patient must reach for a full rep. Can be above or below `start`. */
  target: number
}

export interface ExerciseDef {
  id: string
  nameEn: string
  nameTa: string
  region: Region
  view: CameraView
  /** `auto`: side view picks the more visible side, front view picks the moving limb. */
  side: Side | 'auto'
  angles: Record<string, AngleSpec>
  rep: RepSpec
  formRules: FormRule[]
  /** Spoken when the patient stops short of the target. */
  romCue: CueId
  holdSeconds: number
  targetReps: number
  sets: number
  instructionsEn: string
  instructionsTa: string
  placementEn: string
  placementTa: string
}

/** Per-patient overrides set by the physiotherapist. */
export interface ExerciseParams {
  start?: number
  target?: number
  holdSeconds?: number
  targetReps?: number
  sets?: number
  side?: Side
}
