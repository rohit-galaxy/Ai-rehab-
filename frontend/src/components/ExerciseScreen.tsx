import { useEffect, useMemo, useRef, useState } from 'react'
import { audioCoach } from '../audio/coach'
import { cueText, type CueId } from '../audio/cues'
import { ExerciseEngine, type ExerciseSummary, type FrameResult } from '../exercises/engine'
import type { ExerciseDef, ExerciseParams } from '../exercises/types'
import { api } from '../api'
import { NeuralShadow, neuralExtraCue, neuralModeFromEnv } from '../ai/fusion'
import { drawSkeleton } from '../pose/overlay'
import { useCamera, usePoseService, type FacingMode } from '../pose/usePose'

interface Props {
  def: ExerciseDef
  params?: ExerciseParams
  onDone: (summary: ExerciseSummary) => void
}

const NEURAL_MODE = neuralModeFromEnv(import.meta.env.VITE_NEURAL_MODE)

/** React state is refreshed at this rate; detection and drawing run every frame. */
const UI_UPDATE_MS = 100

const BORDER: Record<FrameResult['status'], string> = {
  good: 'border-green-500',
  bad: 'border-red-500',
  neutral: 'border-slate-500',
}

export function ExerciseScreen({ def, params, onDone }: Props) {
  const [facing, setFacing] = useState<FacingMode>('user')
  const { videoRef, ready, error: camError } = useCamera(facing)
  const { pose, error: poseError } = usePoseService()
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const engine = useMemo(() => new ExerciseEngine(def, params), [def, params])
  const shadow = useMemo(() => new NeuralShadow(NEURAL_MODE), [])
  useEffect(() => {
    void shadow.start()
    return () => {
      const s = shadow.summary()
      if (s.windows > 0) {
        void api.logShadow({
          exercise_id: def.id,
          model_version: s.modelVersion,
          windows: s.windows,
          exercise_mismatch: s.exerciseMismatch,
          fault_disagreements: s.faultDisagreements,
          mean_score: s.meanScore,
          mean_latency_ms: s.meanLatencyMs,
          mean_visibility: s.meanVisibility,
        })
      }
      shadow.stop()
    }
  }, [shadow, def.id])
  const [frame, setFrame] = useState<FrameResult | null>(null)
  const [lastCue, setLastCue] = useState<CueId | null>(null)
  const doneRef = useRef(false)
  const onDoneRef = useRef(onDone)
  useEffect(() => {
    onDoneRef.current = onDone
  }, [onDone])

  useEffect(() => {
    audioCoach.preload(['move_into_frame', 'hold', 'lower_slowly', def.romCue, ...def.formRules.map((r) => r.cue)])
  }, [def])

  useEffect(() => {
    if (!ready || !pose) return
    const video = videoRef.current
    const canvas = canvasRef.current
    const ctx = canvas?.getContext('2d')
    if (!video || !canvas || !ctx) return

    let raf = 0
    let lastUi = 0
    const loop = () => {
      const now = performance.now()
      if (canvas.width !== video.videoWidth) canvas.width = video.videoWidth
      if (canvas.height !== video.videoHeight) canvas.height = video.videoHeight
      const lms = pose.detect(video, now)
      const aspect = video.videoWidth / Math.max(1, video.videoHeight)
      const r = engine.update(lms, aspect, now)
      shadow.push(lms, aspect, { exerciseId: def.id, faultIds: r.activeFaults.map((f) => f.id) })
      drawSkeleton(ctx, lms, r.visible ? r.status : 'neutral', r.faultJointIndices)

      if (r.cue) {
        audioCoach.play(r.cue)
        setLastCue(r.cue)
      } else if (NEURAL_MODE === 'active') {
        const extra = neuralExtraCue(NEURAL_MODE, r.activeFaults.map((f) => f.id), shadow.faultProbs(), def.formRules)
        if (extra) {
          audioCoach.play(extra)
          setLastCue(extra)
        }
      }
      if (now - lastUi > UI_UPDATE_MS || r.events.length > 0) {
        lastUi = now
        setFrame(r)
      }
      if (engine.isFinished && !doneRef.current) {
        doneRef.current = true
        setTimeout(() => onDoneRef.current(engine.summary()), 1500)
        return
      }
      raf = requestAnimationFrame(loop)
    }
    raf = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(raf)
  }, [ready, pose, engine, videoRef, shadow, def.id])

  const finish = () => {
    if (doneRef.current) return
    doneRef.current = true
    onDone(engine.summary())
  }

  const status = frame?.visible ? frame.status : 'neutral'
  const progressPct = Math.round(Math.min(1, Math.max(0, frame?.progress ?? 0)) * 100)
  const repsInSet = frame ? frame.reps - (frame.set - 1) * engine.targetReps : 0
  const message: string = !frame
    ? 'கேமரா தயாராகிறது… / Starting camera…'
    : !frame.visible
      ? cueText('move_into_frame')
      : frame.activeFaults[0]
        ? cueText(frame.activeFaults[0].cue)
        : frame.phase === 'hold'
          ? `${cueText('hold')} ${frame.holdRemaining > 0 ? Math.ceil(frame.holdRemaining) : ''}`
          : lastCue
            ? cueText(lastCue)
            : cueText('good')

  const err = camError ?? poseError
  const mirrored = facing === 'user'

  return (
    <div className="flex h-full flex-col bg-slate-900 text-white">
      <header className="flex items-center justify-between gap-2 px-4 py-2">
        <div>
          <h2 className="text-xl font-bold">{def.nameTa}</h2>
          <p className="text-xs text-slate-400">{def.nameEn}</p>
        </div>
        <div className="flex gap-2">
          <button
            onClick={() => setFacing((f) => (f === 'user' ? 'environment' : 'user'))}
            className="rounded-lg bg-slate-700 px-3 py-2 text-sm"
          >
            🔄 கேமரா
          </button>
          <button onClick={finish} className="rounded-lg bg-slate-700 px-3 py-2 text-sm">
            முடி / Finish
          </button>
        </div>
      </header>

      <div className={`relative mx-2 flex-1 overflow-hidden rounded-2xl border-8 ${BORDER[status]} transition-colors`}>
        <video
          ref={videoRef}
          playsInline
          muted
          className="absolute inset-0 h-full w-full object-contain"
          style={{ transform: mirrored ? 'scaleX(-1)' : undefined }}
        />
        <canvas
          ref={canvasRef}
          className="pointer-events-none absolute inset-0 h-full w-full object-contain"
          style={{ transform: mirrored ? 'scaleX(-1)' : undefined }}
        />
        {err && (
          <div className="absolute inset-0 flex items-center justify-center bg-slate-900/90 p-6 text-center">
            <p>
              கேமரா அல்லது AI மாதிரி ஏற்ற முடியவில்லை.
              <br />
              <span className="text-sm text-slate-400">{err}</span>
            </p>
          </div>
        )}
        {!err && (!ready || !pose) && (
          <div className="absolute inset-0 flex items-center justify-center bg-slate-900/70">
            <p className="animate-pulse text-lg">AI தயாராகிறது… / Loading AI…</p>
          </div>
        )}
        <div className="absolute top-3 left-3 rounded-2xl bg-black/60 px-4 py-2 text-center">
          <div className="text-5xl font-bold tabular-nums">
            {Math.max(0, repsInSet)}
            <span className="text-2xl text-slate-300">/{engine.targetReps}</span>
          </div>
          <div className="text-xs text-slate-300">
            செட் {frame?.set ?? 1}/{engine.sets} · சரி {frame?.correctReps ?? 0}
          </div>
        </div>
        <div className="absolute top-3 right-3 bottom-3 w-4 overflow-hidden rounded-full bg-black/50">
          <div
            className={`absolute bottom-0 w-full rounded-full ${progressPct >= 100 ? 'bg-green-400' : 'bg-sky-400'}`}
            style={{ height: `${progressPct}%` }}
          />
        </div>
      </div>

      <footer
        className={`m-2 rounded-2xl p-4 text-center text-2xl font-semibold ${
          status === 'good' ? 'bg-green-600' : status === 'bad' ? 'bg-red-600' : 'bg-slate-700'
        }`}
        aria-live="polite"
      >
        {message}
      </footer>
    </div>
  )
}
