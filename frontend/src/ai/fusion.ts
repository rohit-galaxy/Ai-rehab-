import type { Point } from '../pose/landmarks'
import type { Prediction, WorkerIn, WorkerOut } from './poseModel.worker'
import type { ModelMeta } from './poseSchema'

/** The neural model only acts once promoted; until then it is logged next to the rules. */
export type FusionMode = 'shadow' | 'active'

export interface ShadowStats {
  windows: number
  exerciseMismatch: number
  faultDisagreements: Record<string, number>
  meanScore: number
  meanLatencyMs: number
  meanVisibility: number
  modelVersion: string
}

export interface RulesView {
  exerciseId: string
  faultIds: string[]
}

const FAULT_THRESHOLD = 0.5

/** Decide which faults to surface. Rules always win unless the model is promoted AND confident. */
export function fuseFaults(mode: FusionMode, rules: string[], neural: Record<string, number>, minConf = 0.8): string[] {
  if (mode === 'shadow') return rules
  const extra = Object.entries(neural).filter(([id, p]) => p >= minConf && !rules.includes(id)).map(([id]) => id)
  return [...rules, ...extra]
}

/** VITE_NEURAL_MODE: anything other than "active" keeps the model in shadow. */
export function neuralModeFromEnv(v: string | undefined): FusionMode {
  return v === 'active' ? 'active' : 'shadow'
}

/**
 * Cue to add on top of the rules: a confident neural-only fault that this exercise has a rule for.
 * Rules keep the veto: this never replaces or silences a rules cue, and returns null in shadow mode.
 */
export function neuralExtraCue<C extends string>(
  mode: FusionMode, rulesFaults: string[], neural: Record<string, number>, rules: { id: string; cue: C }[], minConf = 0.8,
): C | null {
  const extra = fuseFaults(mode, rulesFaults, neural, minConf).filter((id) => !rulesFaults.includes(id))
  return rules.find((r) => extra.includes(r.id))?.cue ?? null
}

export class NeuralShadow {
  private worker: Worker | null = null
  private meta: ModelMeta | null = null
  private buf: Point[][] = []
  private sinceInfer = 0
  private nextId = 0
  private inflight = false
  private pending: RulesView | null = null
  private aspect = 16 / 9
  private visSum = 0
  private latSum = 0
  private scoreSum = 0
  private stats: ShadowStats = {
    windows: 0, exerciseMismatch: 0, faultDisagreements: {}, meanScore: 0, meanLatencyMs: 0, meanVisibility: 0, modelVersion: '',
  }
  latest: Prediction | null = null
  mode: FusionMode

  constructor(mode: FusionMode = 'shadow') {
    this.mode = mode
  }

  /** Resolves false (and the app keeps working on rules alone) if the model can't load. */
  start(base = '/models'): Promise<boolean> {
    return new Promise((resolve) => {
      try {
        this.worker = new Worker(new URL('./poseModel.worker.ts', import.meta.url), { type: 'module' })
      } catch {
        resolve(false)
        return
      }
      this.worker.onmessage = (e: MessageEvent<WorkerOut>) => {
        const m = e.data
        if (m.type === 'ready') {
          this.meta = m.meta
          this.stats.modelVersion = `${m.meta.backbone}:${m.meta.feature_version}`
          resolve(true)
        } else if (m.type === 'result') this.onResult(m.pred)
        else if (m.type === 'error') {
          this.inflight = false
          resolve(false)
        }
      }
      this.worker.postMessage({ type: 'init', base } satisfies WorkerIn)
    })
  }

  push(lms: readonly Point[] | null, aspect: number, rules: RulesView): void {
    if (!this.meta || !this.worker || !lms) return
    this.aspect = aspect
    this.buf.push([...lms])
    if (this.buf.length > this.meta.window) this.buf.shift()
    this.sinceInfer++
    if (this.buf.length < this.meta.window || this.sinceInfer < this.meta.stride || this.inflight) return
    this.sinceInfer = 0
    this.inflight = true
    this.pending = rules
    const id = this.nextId++
    this.visSum += this.buf.reduce((s, f) => s + (f[25]?.visibility ?? 0), 0) / this.buf.length
    this.worker.postMessage({ type: 'infer', id, frames: this.buf, aspect: this.aspect } satisfies WorkerIn)
  }

  private onResult(p: Prediction): void {
    this.inflight = false
    this.latest = p
    const meta = this.meta
    const rules = this.pending
    if (!meta || !rules) return
    const s = this.stats
    s.windows++
    this.latSum += p.latencyMs
    this.scoreSum += p.score
    const top = meta.exercises[p.exercise.indexOf(Math.max(...p.exercise))]
    if (top !== rules.exerciseId) s.exerciseMismatch++
    meta.faults.forEach((id, i) => {
      const neural = p.faults[i] >= FAULT_THRESHOLD
      if (neural !== rules.faultIds.includes(id)) s.faultDisagreements[id] = (s.faultDisagreements[id] ?? 0) + 1
    })
  }

  faultProbs(): Record<string, number> {
    if (!this.meta || !this.latest) return {}
    return Object.fromEntries(this.meta.faults.map((id, i) => [id, this.latest!.faults[i]]))
  }

  summary(): ShadowStats {
    const n = Math.max(1, this.stats.windows)
    return { ...this.stats, meanScore: this.scoreSum / n, meanLatencyMs: this.latSum / n, meanVisibility: this.visSum / n }
  }

  stop(): void {
    this.worker?.terminate()
    this.worker = null
  }
}
