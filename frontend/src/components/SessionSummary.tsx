import type { ExerciseSummary } from '../exercises/engine'
import { EXERCISES_BY_ID } from '../exercises'
import { PainSlider } from './PainSlider'

interface Props {
  results: ExerciseSummary[]
  painAfter: number
  onPainAfterChange: (v: number) => void
  onSubmit: () => void
  submitting: boolean
  error: string | null
}

export function SessionSummary({ results, painAfter, onPainAfterChange, onSubmit, submitting, error }: Props) {
  const totalReps = results.reduce((s, r) => s + r.repsDone, 0)
  const correct = results.reduce((s, r) => s + r.repsCorrect, 0)
  const score = totalReps ? Math.round((correct / totalReps) * 100) : 0

  return (
    <div className="mx-auto flex max-w-xl flex-col gap-5 p-6">
      <h2 className="text-3xl font-bold text-teal-800">இன்றைய முடிவுகள்</h2>
      <p className="-mt-4 text-slate-500">Today's results</p>

      <div className="grid grid-cols-2 gap-3">
        <div className="rounded-2xl bg-white p-4 text-center shadow-sm">
          <div className="text-4xl font-bold">{totalReps}</div>
          <div className="text-sm text-slate-500">மொத்த முறை / Reps</div>
        </div>
        <div className="rounded-2xl bg-white p-4 text-center shadow-sm">
          <div className={`text-4xl font-bold ${score >= 70 ? 'text-green-600' : 'text-amber-600'}`}>{score}%</div>
          <div className="text-sm text-slate-500">சரியான முறை / Form score</div>
        </div>
      </div>

      <ul className="divide-y rounded-2xl bg-white shadow-sm">
        {results.map((r) => {
          const def = EXERCISES_BY_ID[r.exerciseId]
          return (
            <li key={r.exerciseId} className="flex items-center justify-between p-4">
              <div>
                <p className="font-semibold">{def?.nameTa ?? r.exerciseId}</p>
                <p className="text-xs text-slate-500">{def?.nameEn}</p>
              </div>
              <div className="text-right">
                <p className="font-semibold tabular-nums">
                  {r.repsCorrect}/{r.repsDone}
                </p>
                <p className="text-xs text-slate-500">{r.formScore}%</p>
              </div>
            </li>
          )
        })}
        {results.length === 0 && <li className="p-4 text-slate-500">பயிற்சிகள் எதுவும் செய்யப்படவில்லை.</li>}
      </ul>

      <PainSlider
        value={painAfter}
        onChange={onPainAfterChange}
        labelTa="பயிற்சிக்குப் பிறகு வலி எவ்வளவு?"
        labelEn="How much pain do you have now?"
      />

      {error && <p className="rounded-xl bg-red-50 p-3 text-red-700">{error}</p>}

      <button
        onClick={onSubmit}
        disabled={submitting}
        className="rounded-2xl bg-teal-700 py-4 text-xl font-semibold text-white disabled:opacity-50"
      >
        {submitting ? 'சேமிக்கிறது… / Saving…' : 'சேமி / Save'}
      </button>
    </div>
  )
}
