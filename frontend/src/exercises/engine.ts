import type { CueId } from '../audio/cues'
import { angleAt, angleFromVertical, avgVisibility } from '../pose/geometry'
import { jointIndex, type Joint, type Landmarks, type Side } from '../pose/landmarks'
import type { AngleSpec, Angles, ExerciseDef, ExerciseParams, FormRule, Phase } from './types'

/** Progress thresholds (0 = start angle, 1 = target angle). Gap gives hysteresis. */
const REST_BELOW = 0.2
const MOVE_ABOVE = 0.35
const HOLD_EXIT_BELOW = 0.85
const MIN_VISIBILITY = 0.6
/** A fault must persist this many consecutive frames before it counts (filters jitter). */
const FAULT_FRAMES = 4
const FAULT_CUE_INTERVAL_MS = 2000
const OUT_OF_FRAME_CUE_INTERVAL_MS = 4000

export type FrameStatus = 'good' | 'bad' | 'neutral'

export type EngineEvent =
  | { type: 'rep'; count: number; correct: boolean; faults: string[] }
  | { type: 'partial' }
  | { type: 'hold_start' }
  | { type: 'hold_done' }
  | { type: 'set_complete'; set: number }
  | { type: 'exercise_complete' }

export interface FrameResult {
  status: FrameStatus
  visible: boolean
  phase: Phase
  side: Side
  angles: Angles
  progress: number
  activeFaults: FormRule[]
  faultJointIndices: number[]
  reps: number
  correctReps: number
  set: number
  holdRemaining: number
  events: EngineEvent[]
  cue: CueId | null
}

export interface ExerciseSummary {
  exerciseId: string
  side: Side
  repsDone: number
  repsCorrect: number
  setsDone: number
  formScore: number
  errorCounts: Record<string, number>
  maxProgress: number
}

function computeAngle(lms: Landmarks, spec: AngleSpec, side: Side, aspect: number): number {
  if (spec.kind === 'joint') {
    const [a, b, c] = spec.joints.map((j) => lms[jointIndex(j, side)])
    return angleAt(a, b, c, aspect)
  }
  return angleFromVertical(lms[jointIndex(spec.from, side)], lms[jointIndex(spec.to, side)], aspect)
}

function specJoints(spec: AngleSpec): Joint[] {
  return spec.kind === 'joint' ? [...spec.joints] : [spec.from, spec.to]
}

export class ExerciseEngine {
  readonly def: ExerciseDef
  readonly start: number
  readonly target: number
  readonly holdMs: number
  readonly targetReps: number
  readonly sets: number
  private readonly fixedSide: Side | null
  private readonly requiredJoints: Joint[]

  private phase: Phase = 'waiting'
  private side: Side = 'left'
  private reps = 0
  private correctReps = 0
  private setsDone = 0
  private repsInSet = 0
  private holdStartedAt = 0
  private holdOk = false
  private repMaxProgress = 0
  private maxProgress = 0
  private repFaults = new Set<string>()
  private faultStreak = new Map<string, number>()
  private errorCounts: Record<string, number> = {}
  private lastCueAt = -Infinity
  private lastOutOfFrameCueAt = -Infinity
  private finished = false
  private now = 0

  constructor(def: ExerciseDef, params: ExerciseParams = {}) {
    this.def = def
    this.start = params.start ?? def.rep.start
    this.target = params.target ?? def.rep.target
    this.holdMs = (params.holdSeconds ?? def.holdSeconds) * 1000
    this.targetReps = params.targetReps ?? def.targetReps
    this.sets = params.sets ?? def.sets
    this.fixedSide = params.side ?? (def.side === 'auto' ? null : def.side)
    if (this.fixedSide) this.side = this.fixedSide
    const joints = new Set<Joint>()
    Object.values(def.angles).forEach((s) => specJoints(s).forEach((j) => joints.add(j)))
    this.requiredJoints = [...joints]
  }

  private progressOf(angle: number): number {
    return (angle - this.start) / (this.target - this.start)
  }

  private visibilityFor(lms: Landmarks, side: Side): number {
    return avgVisibility(lms, this.requiredJoints.map((j) => jointIndex(j, side)))
  }

  /** Side is only re-chosen at rest so it can't flip mid-rep. */
  private chooseSide(lms: Landmarks, aspect: number): void {
    if (this.fixedSide) return
    if (this.def.view === 'side') {
      this.side = this.visibilityFor(lms, 'left') >= this.visibilityFor(lms, 'right') ? 'left' : 'right'
      return
    }
    const spec = this.def.angles[this.def.rep.angle]
    const pl = this.progressOf(computeAngle(lms, spec, 'left', aspect))
    const pr = this.progressOf(computeAngle(lms, spec, 'right', aspect))
    const visL = this.visibilityFor(lms, 'left') >= MIN_VISIBILITY
    const visR = this.visibilityFor(lms, 'right') >= MIN_VISIBILITY
    if (visL && visR) this.side = pl >= pr ? 'left' : 'right'
    else if (visR) this.side = 'right'
    else this.side = 'left'
  }

  get isFinished(): boolean {
    return this.finished
  }

  /**
   * Feed one frame. `aspect` is video width / height; `now` is a monotonic ms timestamp.
   * Pass `lms = null` when no person was detected.
   */
  update(lms: Landmarks | null, aspect: number, now: number): FrameResult {
    const events: EngineEvent[] = []
    let cue: CueId | null = null
    this.now = now

    if (lms && (this.phase === 'waiting' || this.phase === 'rest')) this.chooseSide(lms, aspect)

    const visible = !!lms && this.visibilityFor(lms, this.side) >= MIN_VISIBILITY
    if (!lms || !visible) {
      this.faultStreak.clear()
      if (now - this.lastOutOfFrameCueAt >= OUT_OF_FRAME_CUE_INTERVAL_MS) {
        cue = 'move_into_frame'
        this.lastOutOfFrameCueAt = now
        this.lastCueAt = now
      }
      return this.result({ status: 'neutral', visible: false, angles: {}, progress: 0, faults: [], events, cue })
    }

    const angles: Angles = {}
    for (const [name, spec] of Object.entries(this.def.angles)) {
      angles[name] = computeAngle(lms, spec, this.side, aspect)
    }
    const progress = this.progressOf(angles[this.def.rep.angle])
    this.repMaxProgress = Math.max(this.repMaxProgress, progress)
    this.maxProgress = Math.max(this.maxProgress, progress)

    if (!this.finished) this.step(progress, now, events)

    const ctx = { lms, side: this.side, aspect, phase: this.phase }
    const active: FormRule[] = []
    for (const rule of this.def.formRules) {
      const phases = rule.phases ?? ['moving', 'hold', 'returning']
      const failing = phases.includes(this.phase) && rule.fault(angles, ctx)
      const streak = failing ? (this.faultStreak.get(rule.id) ?? 0) + 1 : 0
      this.faultStreak.set(rule.id, streak)
      if (streak >= FAULT_FRAMES) {
        active.push(rule)
        this.repFaults.add(rule.id)
      }
    }

    cue = this.pickCue(events, active, now)
    const status: FrameStatus = active.length > 0 ? 'bad' : 'good'
    return this.result({ status, visible: true, angles, progress, faults: active, events, cue })
  }

  private step(p: number, now: number, events: EngineEvent[]): void {
    switch (this.phase) {
      case 'waiting':
      case 'rest':
        if (p < REST_BELOW) this.phase = 'rest'
        else if (this.phase === 'rest' && p > MOVE_ABOVE) this.beginRep()
        break
      case 'moving':
        if (p >= 1) {
          this.phase = 'hold'
          this.holdStartedAt = now
          this.holdOk = this.holdMs === 0
          events.push({ type: 'hold_start' })
        } else if (p < REST_BELOW) {
          this.phase = 'rest'
          events.push({ type: 'partial' })
        }
        break
      case 'hold':
        if (!this.holdOk && now - this.holdStartedAt >= this.holdMs) {
          this.holdOk = true
          events.push({ type: 'hold_done' })
        }
        if (p < HOLD_EXIT_BELOW) this.phase = 'returning'
        break
      case 'returning':
        if (p >= 1 && !this.holdOk) {
          this.phase = 'hold'
          this.holdStartedAt = now
        } else if (p < REST_BELOW) {
          this.completeRep(events)
        }
        break
    }
  }

  private beginRep(): void {
    this.phase = 'moving'
    this.repFaults.clear()
    this.repMaxProgress = 0
    this.holdOk = false
  }

  private completeRep(events: EngineEvent[]): void {
    this.phase = 'rest'
    this.reps++
    this.repsInSet++
    const faults = [...this.repFaults]
    if (!this.holdOk) faults.push('hold_too_short')
    for (const f of faults) this.errorCounts[f] = (this.errorCounts[f] ?? 0) + 1
    const correct = faults.length === 0
    if (correct) this.correctReps++
    events.push({ type: 'rep', count: this.repsInSet, correct, faults })

    if (this.repsInSet >= this.targetReps) {
      this.setsDone++
      this.repsInSet = 0
      if (this.setsDone >= this.sets) {
        this.finished = true
        events.push({ type: 'exercise_complete' })
      } else {
        events.push({ type: 'set_complete', set: this.setsDone })
      }
    }
  }

  private pickCue(events: EngineEvent[], active: FormRule[], now: number): CueId | null {
    let cue: CueId | null = null
    for (const e of events) {
      if (e.type === 'exercise_complete') cue = 'exercise_complete'
      else if (e.type === 'set_complete') cue = 'set_complete'
      else if (e.type === 'rep' && !cue) {
        if (e.correct) cue = `n${Math.min(e.count, 20)}` as CueId
        else if (e.faults.includes('hold_too_short')) cue = 'hold_longer'
        else cue = 'try_again'
      } else if (e.type === 'partial') cue = this.def.romCue
      else if (e.type === 'hold_start') cue = this.holdMs > 0 ? 'hold' : null
      else if (e.type === 'hold_done') cue = 'lower_slowly'
    }
    // Event cues are immediate; corrective cues are throttled.
    if (cue) {
      this.lastCueAt = now
      return cue
    }
    if (active.length > 0 && now - this.lastCueAt >= FAULT_CUE_INTERVAL_MS) {
      this.lastCueAt = now
      return active[0].cue
    }
    return null
  }

  private result(r: {
    status: FrameStatus
    visible: boolean
    angles: Angles
    progress: number
    faults: FormRule[]
    events: EngineEvent[]
    cue: CueId | null
  }): FrameResult {
    const faultJointIndices = r.faults.flatMap((f) => f.joints.map((j) => jointIndex(j, this.side)))
    const holdRemaining =
      this.phase === 'hold' && !this.holdOk
        ? Math.max(0, this.holdMs - (this.now - this.holdStartedAt)) / 1000
        : 0
    return {
      status: r.status,
      visible: r.visible,
      phase: this.phase,
      side: this.side,
      angles: r.angles,
      progress: r.progress,
      activeFaults: r.faults,
      faultJointIndices,
      reps: this.reps,
      correctReps: this.correctReps,
      set: Math.min(this.setsDone + 1, this.sets),
      holdRemaining,
      events: r.events,
      cue: r.cue,
    }
  }

  summary(): ExerciseSummary {
    return {
      exerciseId: this.def.id,
      side: this.side,
      repsDone: this.reps,
      repsCorrect: this.correctReps,
      setsDone: this.setsDone,
      formScore: this.reps === 0 ? 0 : Math.round((this.correctReps / this.reps) * 100),
      errorCounts: { ...this.errorCounts },
      maxProgress: Math.round(Math.max(0, this.maxProgress) * 100) / 100,
    }
  }
}
