import { useEffect, useState } from 'react'
import { api, type Adherence, type SessionRecord } from '../api'
import { EXERCISES_BY_ID } from '../exercises'

const STATUS_STYLE = {
  done: 'bg-green-500',
  partial: 'bg-amber-400',
  missed: 'bg-slate-200',
} as const

function PainChart({ points }: { points: Adherence['pain'] }) {
  const data = points.filter((p) => p.pain_after !== null)
  if (data.length < 2) return <p className="text-sm text-slate-500">போதுமான தரவு இல்லை / Not enough data yet</p>
  const w = 300
  const h = 100
  const x = (i: number) => (i / (data.length - 1)) * w
  const y = (v: number) => h - (v / 10) * h
  const path = data.map((p, i) => `${i ? 'L' : 'M'}${x(i)},${y(p.pain_after ?? 0)}`).join(' ')
  return (
    <svg viewBox={`-10 -10 ${w + 20} ${h + 20}`} className="w-full" role="img" aria-label="Pain trend">
      {[0, 5, 10].map((v) => (
        <line key={v} x1={0} x2={w} y1={y(v)} y2={y(v)} className="stroke-slate-200" />
      ))}
      <path d={path} fill="none" className="stroke-red-500" strokeWidth={3} />
      {data.map((p, i) => (
        <circle key={i} cx={x(i)} cy={y(p.pain_after ?? 0)} r={4} className="fill-red-500" />
      ))}
    </svg>
  )
}

export function HistoryPage() {
  const [adh, setAdh] = useState<Adherence | null>(null)
  const [sessions, setSessions] = useState<SessionRecord[]>([])
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    Promise.all([api.adherence(30), api.history(30)])
      .then(([a, s]) => {
        setAdh(a)
        setSessions(s)
      })
      .catch((e: unknown) => setError(String(e)))
  }, [])

  if (error) return <p className="p-6 text-red-600">{error}</p>
  if (!adh) return <p className="p-6 text-slate-500">ஏற்றுகிறது… / Loading…</p>

  return (
    <div className="mx-auto flex max-w-xl flex-col gap-5 p-6">
      <h1 className="text-3xl font-bold text-teal-800">என் முன்னேற்றம்</h1>
      <p className="-mt-4 text-slate-500">My progress (30 days)</p>

      <section className="rounded-2xl bg-white p-5 shadow-sm">
        <div className="flex items-baseline justify-between">
          <h2 className="font-semibold">பின்பற்றுதல் / Adherence</h2>
          <span className="text-3xl font-bold">{Math.round(adh.adherence_pct)}%</span>
        </div>
        <p className="mb-3 text-sm text-slate-500">
          {adh.completed_days} / {adh.eligible_days} நாட்கள் · streak {adh.current_streak}
        </p>
        <div className="grid grid-cols-10 gap-1">
          {adh.calendar.map((d) => (
            <div
              key={d.date}
              title={`${d.date}: ${d.status}`}
              className={`aspect-square rounded ${STATUS_STYLE[d.status]}`}
            />
          ))}
        </div>
        <div className="mt-2 flex gap-3 text-xs text-slate-500">
          <span>🟩 முடிந்தது / done</span>
          <span>🟨 பாதி / partial</span>
          <span>⬜ தவறியது / missed</span>
        </div>
      </section>

      <section className="rounded-2xl bg-white p-5 shadow-sm">
        <h2 className="mb-2 font-semibold">வலி / Pain after exercise</h2>
        <PainChart points={adh.pain} />
        {adh.pain_rising && (
          <p className="mt-2 rounded-lg bg-red-50 p-2 text-sm text-red-700">
            வலி அதிகரித்து வருகிறது. உங்கள் பிசியோதெரபிஸ்டிடம் பேசுங்கள். / Pain is rising; talk to your physio.
          </p>
        )}
      </section>

      <section className="rounded-2xl bg-white shadow-sm">
        <h2 className="p-5 pb-2 font-semibold">அமர்வுகள் / Sessions</h2>
        <ul className="divide-y">
          {sessions.map((s) => (
            <li key={s.id} className="p-4">
              <div className="flex justify-between">
                <span className="font-medium">
                  {new Date(s.started_at).toLocaleString('ta-IN', { dateStyle: 'medium', timeStyle: 'short' })}
                </span>
                <span className={s.completed ? 'text-green-600' : 'text-amber-600'}>
                  {s.completed ? '✅' : '◐'}
                </span>
              </div>
              <p className="text-xs text-slate-500">
                {s.exercises
                  .map((e) => `${EXERCISES_BY_ID[e.exercise_id]?.nameEn ?? e.exercise_id} ${e.reps_correct}/${e.reps_done}`)
                  .join(' · ')}
              </p>
              <p className="text-xs text-slate-500">
                வலி / pain: {s.pain_before ?? '–'} → {s.pain_after ?? '–'}
              </p>
            </li>
          ))}
          {sessions.length === 0 && <li className="p-4 text-slate-500">இன்னும் அமர்வுகள் இல்லை / No sessions yet</li>}
        </ul>
      </section>
    </div>
  )
}
