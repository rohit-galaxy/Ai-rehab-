import { useEffect, useState } from 'react'
import { api, type AlertItem, type PatientReport, type PatientRisk, type PatientSummary } from '../api'

/** Missed this many days in a row = flagged (matches the planned WhatsApp alert rule). */
const MISSED_ALERT_DAYS = 2
const HIGH_PAIN = 7

export function PhysioPage() {
  const [patients, setPatients] = useState<PatientSummary[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [alerts, setAlerts] = useState<AlertItem[]>([])
  const [reports, setReports] = useState<Record<number, PatientReport | 'loading'>>({})
  const [risks, setRisks] = useState<Record<number, PatientRisk>>({})

  useEffect(() => {
    api.alerts().then(setAlerts).catch(() => undefined)
  }, [])

  const loadReport = (id: number) => {
    setReports((r) => ({ ...r, [id]: 'loading' }))
    api.patientRisk(id).then((k) => setRisks((r) => ({ ...r, [id]: k }))).catch(() => undefined)
    api.patientReport(id).then((rep) => setReports((r) => ({ ...r, [id]: rep })))
  }

  useEffect(() => {
    api.physioPatients().then(setPatients).catch((e: unknown) => setError(String(e)))
  }, [])

  if (error) return <p className="p-6 text-red-600">{error}</p>
  if (!patients) return <p className="p-6 text-slate-500">Loading…</p>

  return (
    <div className="mx-auto max-w-3xl p-6">
      <h1 className="mb-4 text-3xl font-bold text-teal-800">My patients</h1>
      {alerts.length > 0 && (
        <div className="mb-4 rounded-2xl border border-red-300 bg-red-50 p-4" role="alert">
          <p className="font-semibold text-red-800">Red-flag messages from patients</p>
          <ul className="mt-1 list-disc pl-5 text-sm text-red-900">
            {alerts.map((a) => (
              <li key={a.id}>
                Patient #{a.patient_id}: {a.detail}
              </li>
            ))}
          </ul>
        </div>
      )}
      <div className="overflow-x-auto rounded-2xl bg-white shadow-sm">
        <table className="w-full text-left text-sm">
          <thead className="border-b text-slate-500">
            <tr>
              <th className="p-3">Patient</th>
              <th className="p-3">14-day adherence</th>
              <th className="p-3">Last pain</th>
              <th className="p-3">Alerts</th>
              <th className="p-3">AI summary</th>
            </tr>
          </thead>
          <tbody className="divide-y">
            {patients.map((p) => {
              const alerts = [
                p.missed_in_a_row >= MISSED_ALERT_DAYS && `Missed ${p.missed_in_a_row} days`,
                p.pain_rising && 'Pain rising',
                p.last_pain !== null && p.last_pain >= HIGH_PAIN && 'High pain',
              ].filter(Boolean) as string[]
              return (
                <tr key={p.id}>
                  <td className="p-3">
                    <p className="font-medium">{p.name}</p>
                    <p className="text-xs text-slate-500">
                      {p.phone} · {p.surgery_type ?? '—'}
                    </p>
                  </td>
                  <td className="p-3 font-semibold">{Math.round(p.adherence_pct)}%</td>
                  <td className="p-3">{p.last_pain ?? '—'}</td>
                  <td className="p-3">
                    {alerts.length === 0 ? (
                      <span className="text-green-600">OK</span>
                    ) : (
                      alerts.map((a) => (
                        <span key={a} className="mr-1 inline-block rounded-full bg-red-100 px-2 py-0.5 text-xs text-red-700">
                          {a}
                        </span>
                      ))
                    )}
                  </td>
                  <td className="p-3 text-xs">
                    {reports[p.id] === 'loading' ? (
                      '…'
                    ) : reports[p.id] ? (
                      <ReportView r={reports[p.id] as PatientReport} risk={risks[p.id]} />
                    ) : (
                      <button onClick={() => loadReport(p.id)} className="rounded bg-teal-700 px-2 py-1 text-white">
                        Generate
                      </button>
                    )}
                  </td>
                </tr>
              )
            })}
            {patients.length === 0 && (
              <tr>
                <td className="p-3 text-slate-500" colSpan={5}>
                  No patients yet.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      <p className="mt-3 text-xs text-slate-400">
        Exercise assignment and WhatsApp alerts are coming in Phase 2.
      </p>
    </div>
  )
}

function ReportView({ r, risk }: { r: PatientReport; risk?: PatientRisk }) {
  return (
    <div className="max-w-xs space-y-1">
      {risk && (
        <p className={risk.level === 'high' ? 'font-semibold text-red-700' : 'font-semibold'}>
          {Math.round(risk.dropout_probability * 100)}% chance of stopping within {risk.horizon_days} days ({risk.level})
          {risk.factors.length > 0 && (
            <span className="block font-normal text-slate-500">
              Drivers: {risk.factors.map((f) => `${f.feature} ${f.effect > 0 ? '+' : ''}${f.effect}`).join(', ')}
            </span>
          )}
        </p>
      )}
      <p>{r.summary}</p>
      {r.concerns.map((c) => (
        <p key={c} className="text-red-700">
          ! {c}
        </p>
      ))}
      {r.suggestions.map((c) => (
        <p key={c}>- {c}</p>
      ))}
      <p className="text-slate-400">{r.source === 'llm' ? 'AI-written, numbers verified' : 'Auto summary'}</p>
    </div>
  )
}
