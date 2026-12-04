import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api, type PlanItem, type SessionPayload } from '../api'
import { audioCoach } from '../audio/coach'
import { ExerciseScreen } from '../components/ExerciseScreen'
import { PainSlider } from '../components/PainSlider'
import { PlacementGuide } from '../components/PlacementGuide'
import { SessionSummary } from '../components/SessionSummary'
import { EXERCISES_BY_ID } from '../exercises'
import type { ExerciseSummary } from '../exercises/engine'

type Step =
  | { kind: 'pain_before' }
  | { kind: 'guide'; index: number }
  | { kind: 'active'; index: number }
  | { kind: 'summary' }
  | { kind: 'saved' }

/** Pain at or above this before starting triggers a "check with your physio" warning. */
const HIGH_PAIN = 7

function toPayload(r: ExerciseSummary): SessionPayload['exercises'][number] {
  return {
    exercise_id: r.exerciseId,
    side: r.side,
    reps_done: r.repsDone,
    reps_correct: r.repsCorrect,
    sets_done: r.setsDone,
    form_score: r.formScore,
    max_progress: r.maxProgress,
    error_counts: r.errorCounts,
  }
}

export function SessionPage() {
  const navigate = useNavigate()
  const [items, setItems] = useState<PlanItem[] | null>(null)
  const [step, setStep] = useState<Step>({ kind: 'pain_before' })
  const [painBefore, setPainBefore] = useState(2)
  const [painAfter, setPainAfter] = useState(2)
  const [results, setResults] = useState<ExerciseSummary[]>([])
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const startedAt = useRef<Date | null>(null)

  useEffect(() => {
    api
      .todayPlan()
      .then((p) => setItems(p.exercises.filter((e) => EXERCISES_BY_ID[e.exercise_id])))
      .catch((e: unknown) => setError(String(e)))
    return () => audioCoach.stop()
  }, [])

  const advance = useCallback(
    (from: number) => {
      if (!items) return
      if (from + 1 < items.length) setStep({ kind: 'guide', index: from + 1 })
      else {
        setStep({ kind: 'summary' })
        audioCoach.play('session_complete')
      }
    },
    [items],
  )

  const handleDone = (index: number, summary: ExerciseSummary) => {
    setResults((rs) => [...rs, summary])
    advance(index)
  }

  async function submit() {
    setSubmitting(true)
    setError(null)
    try {
      await api.saveSession({
        started_at: (startedAt.current ?? new Date()).toISOString(),
        ended_at: new Date().toISOString(),
        pain_before: painBefore,
        pain_after: painAfter,
        exercises: results.filter((r) => r.repsDone > 0).map(toPayload),
      })
      setStep({ kind: 'saved' })
    } catch (e) {
      setError(`சேமிக்க முடியவில்லை / Could not save: ${String(e)}`)
    } finally {
      setSubmitting(false)
    }
  }

  if (error && !items) return <p className="p-6 text-red-600">{error}</p>
  if (!items) return <p className="p-6 text-slate-500">ஏற்றுகிறது… / Loading…</p>

  switch (step.kind) {
    case 'pain_before':
      return (
        <div className="mx-auto flex max-w-xl flex-col gap-5 p-6">
          <h1 className="text-3xl font-bold text-teal-800">தொடங்கும் முன்</h1>
          <PainSlider
            value={painBefore}
            onChange={setPainBefore}
            labelTa="இப்போது வலி எவ்வளவு?"
            labelEn="How much pain do you have right now?"
          />
          {painBefore >= HIGH_PAIN && (
            <p className="rounded-xl bg-red-50 p-3 text-red-800">
              வலி அதிகமாக உள்ளது. பயிற்சி செய்யும் முன் உங்கள் பிசியோதெரபிஸ்டிடம் பேசுங்கள்.
              <br />
              <span className="text-sm">Your pain is high. Please talk to your physiotherapist before exercising.</span>
            </p>
          )}
          <button
            onClick={() => {
              audioCoach.unlock()
              audioCoach.play('stop_if_pain')
              startedAt.current = new Date()
              setStep({ kind: 'guide', index: 0 })
            }}
            className="rounded-2xl bg-teal-700 py-4 text-xl font-semibold text-white"
          >
            அடுத்து / Next
          </button>
        </div>
      )
    case 'guide': {
      const item = items[step.index]
      return (
        <PlacementGuide
          def={EXERCISES_BY_ID[item.exercise_id]}
          index={step.index}
          total={items.length}
          onStart={() => {
            audioCoach.unlock()
            audioCoach.play('start')
            setStep({ kind: 'active', index: step.index })
          }}
          onSkip={() => advance(step.index)}
        />
      )
    }
    case 'active': {
      const item = items[step.index]
      return (
        <div className="fixed inset-0 z-50">
          <ExerciseScreen
            key={item.assignment_id}
            def={EXERCISES_BY_ID[item.exercise_id]}
            params={item.params}
            onDone={(summary) => handleDone(step.index, summary)}
          />
        </div>
      )
    }
    case 'summary':
      return (
        <SessionSummary
          results={results}
          painAfter={painAfter}
          onPainAfterChange={setPainAfter}
          onSubmit={submit}
          submitting={submitting}
          error={error}
        />
      )
    case 'saved':
      return (
        <div className="mx-auto flex max-w-xl flex-col items-center gap-5 p-10 text-center">
          <div className="text-7xl">🎉</div>
          <h2 className="text-3xl font-bold text-teal-800">சேமிக்கப்பட்டது!</h2>
          <p className="text-slate-600">Saved. See you tomorrow!</p>
          {painAfter >= HIGH_PAIN && (
            <p className="rounded-xl bg-red-50 p-3 text-red-800">
              வலி அதிகமாக இருந்தால் உங்கள் பிசியோதெரபிஸ்டை தொடர்பு கொள்ளுங்கள்.
              <br />
              <span className="text-sm">If the pain stays high, contact your physiotherapist.</span>
            </p>
          )}
          <div className="flex gap-3">
            <button onClick={() => navigate('/')} className="rounded-xl bg-teal-700 px-6 py-3 text-white">
              முகப்பு / Home
            </button>
            <Link to="/history" className="rounded-xl border border-slate-300 px-6 py-3">
              வரலாறு / History
            </Link>
          </div>
        </div>
      )
  }
}
