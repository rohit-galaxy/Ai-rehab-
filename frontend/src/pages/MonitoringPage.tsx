import { useEffect, useState } from 'react'
import { api, type Monitoring } from '../api'

const pct = (v: number) => `${(v * 100).toFixed(1)}%`

export function MonitoringPage() {
  const [m, setM] = useState<Monitoring | null>(null)
  useEffect(() => {
    api.monitoring().then(setM).catch(() => undefined)
  }, [])
  if (!m) return <p className="p-6 text-slate-500">Loading…</p>
  const drifting = m.visibility_drift !== null && m.visibility_drift < -0.1
  return (
    <div className="mx-auto max-w-4xl space-y-4 p-6">
      <h1 className="text-3xl font-bold text-teal-800">AI monitoring</h1>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        {[
          ['Coach replies', m.chat_messages],
          ['Guardrail hits', m.guardrail_hits],
          ['Coach latency', m.mean_chat_latency_ms === null ? '-' : `${Math.round(m.mean_chat_latency_ms)} ms`],
          ['Visibility drift', m.visibility_drift === null ? '-' : m.visibility_drift.toFixed(2)],
        ].map(([k, v]) => (
          <div key={k as string} className="rounded-2xl bg-white p-4 shadow-sm">
            <p className="text-xs text-slate-500">{k}</p>
            <p className="text-xl font-semibold">{v}</p>
          </div>
        ))}
      </div>
      {drifting && <p className="rounded-xl bg-amber-100 p-3 text-sm text-amber-900">Pose visibility fell versus last week: check camera placement guidance.</p>}
      <div className="overflow-x-auto rounded-2xl bg-white shadow-sm">
        <table className="w-full text-left text-sm">
          <thead className="border-b text-slate-500">
            <tr>
              {['Exercise', 'Model', 'Runs', 'Exercise mismatch', 'Fault disagreements / window', 'Latency'].map((h) => (
                <th key={h} className="p-3">
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y">
            {m.shadow.map((s) => (
              <tr key={s.exercise_id + s.model_version}>
                <td className="p-3">{s.exercise_id}</td>
                <td className="p-3">{s.model_version}</td>
                <td className="p-3">{s.runs}</td>
                <td className="p-3">{pct(s.exercise_mismatch_rate)}</td>
                <td className="p-3">{s.fault_disagreement_per_window.toFixed(3)}</td>
                <td className="p-3">{s.mean_latency_ms.toFixed(1)} ms</td>
              </tr>
            ))}
            {m.shadow.length === 0 && (
              <tr>
                <td className="p-3 text-slate-500" colSpan={6}>
                  No shadow-mode data yet.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      <p className="text-xs text-slate-400">Promote the neural model out of shadow mode only when mismatch stays low and the offline test gates pass.</p>
    </div>
  )
}
