import { CoachChat } from '../ai/CoachChat'
import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, type Adherence, type TodayPlan } from '../api'
import { EXERCISES_BY_ID } from '../exercises'

const REGION_ICON: Record<string, string> = { knee: '🦵', shoulder: '💪', hip: '🧍', back: '🧘' }

export function TodayPage() {
  const [plan, setPlan] = useState<TodayPlan | null>(null)
  const [adh, setAdh] = useState<Adherence | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    Promise.all([api.todayPlan(), api.adherence(7)])
      .then(([p, a]) => {
        setPlan(p)
        setAdh(a)
      })
      .catch((e: unknown) => setError(String(e)))
  }, [])

  if (error) return <p className="p-6 text-red-600">{error}</p>
  if (!plan) return <p className="p-6 text-slate-500">ஏற்றுகிறது… / Loading…</p>

  const exercises = plan.exercises.filter((e) => EXERCISES_BY_ID[e.exercise_id])

  return (
    <div className="mx-auto flex max-w-xl flex-col gap-5 p-6">
      <div>
        <h1 className="text-3xl font-bold text-teal-800">இன்றைய பயிற்சிகள்</h1>
        <p className="text-slate-500">Today's exercises · {new Date(plan.date).toLocaleDateString('ta-IN')}</p>
      </div>

      {plan.completed_today ? (
        <div className="rounded-2xl bg-green-50 p-4 text-green-800">
          ✅ இன்றைய பயிற்சிகள் முடிந்தது! / Today's exercises are done.
        </div>
      ) : (
        <div className="rounded-2xl bg-amber-50 p-4 text-amber-900">
          ⏰ இன்னும் பயிற்சி செய்யவில்லை / Not done yet today
        </div>
      )}

      {adh && (
        <div className="grid grid-cols-3 gap-3 text-center">
          <div className="rounded-2xl bg-white p-3 shadow-sm">
            <div className="text-2xl font-bold">{adh.current_streak}🔥</div>
            <div className="text-xs text-slate-500">தொடர் நாட்கள் / Streak</div>
          </div>
          <div className="rounded-2xl bg-white p-3 shadow-sm">
            <div className="text-2xl font-bold">{Math.round(adh.adherence_pct)}%</div>
            <div className="text-xs text-slate-500">7 நாள் / 7-day</div>
          </div>
          <div className="rounded-2xl bg-white p-3 shadow-sm">
            <div className="text-2xl font-bold">{adh.avg_form_score ?? '–'}</div>
            <div className="text-xs text-slate-500">சரி % / Form</div>
          </div>
        </div>
      )}

      <ul className="divide-y rounded-2xl bg-white shadow-sm">
        {exercises.map((e) => (
          <li key={e.assignment_id} className="flex items-center gap-4 p-4">
            <span className="text-3xl">{REGION_ICON[e.region] ?? '🏃'}</span>
            <div className="flex-1">
              <p className="font-semibold">{e.name_ta}</p>
              <p className="text-xs text-slate-500">{e.name_en}</p>
            </div>
            <span className="text-sm whitespace-nowrap text-slate-600">
              {e.sets} × {e.reps}
            </span>
          </li>
        ))}
        {exercises.length === 0 && (
          <li className="p-4 text-slate-500">
            பயிற்சிகள் ஒதுக்கப்படவில்லை. உங்கள் பிசியோதெரபிஸ்டை தொடர்பு கொள்ளுங்கள்.
            <br />
            No exercises assigned yet.
          </li>
        )}
      </ul>

      {exercises.length > 0 && (
        <Link
          to="/session"
          className="rounded-2xl bg-teal-700 py-5 text-center text-2xl font-semibold text-white active:bg-teal-800"
        >
          ▶ பயிற்சி தொடங்கு / Start
        </Link>
      )}

      <CoachChat />
    </div>
  )
}
