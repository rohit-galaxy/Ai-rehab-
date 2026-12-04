import type { ExerciseParams } from './exercises/types'

const BASE = import.meta.env.VITE_API_BASE ?? '/api'
const TOKEN_KEY = 'rehab.token'

export interface User {
  id: number
  role: 'patient' | 'physio'
  name: string
  phone: string
  language: string
}

export interface PlanItem {
  assignment_id: number
  exercise_id: string
  name_en: string
  name_ta: string
  region: string
  sets: number
  reps: number
  params: ExerciseParams
}

export interface TodayPlan {
  date: string
  exercises: PlanItem[]
  completed_today: boolean
  sessions_today: number
}

export interface SessionExercisePayload {
  exercise_id: string
  side: 'left' | 'right' | null
  reps_done: number
  reps_correct: number
  sets_done: number
  form_score: number
  max_progress: number
  error_counts: Record<string, number>
}

export interface SessionPayload {
  started_at: string
  ended_at: string
  pain_before: number | null
  pain_after: number | null
  exercises: SessionExercisePayload[]
}

export interface SessionRecord extends Omit<SessionPayload, 'ended_at'> {
  id: number
  ended_at: string | null
  session_date: string
  completed: boolean
}

export interface Adherence {
  days: number
  eligible_days: number
  completed_days: number
  adherence_pct: number
  current_streak: number
  missed_in_a_row: number
  calendar: { date: string; status: 'done' | 'partial' | 'missed' }[]
  pain: { date: string; pain_before: number | null; pain_after: number | null }[]
  pain_rising: boolean
  avg_form_score: number | null
}

export interface PatientSummary {
  id: number
  name: string
  phone: string
  surgery_type: string | null
  adherence_pct: number
  missed_in_a_row: number
  last_pain: number | null
  pain_rising: boolean
}

export interface ChatReply {
  reply: string
  sources: string[]
  guardrail: string | null
  latency_ms: number
}
export interface ShadowPayload {
  exercise_id: string
  model_version: string
  windows: number
  exercise_mismatch: number
  fault_disagreements: Record<string, number>
  mean_score: number
  mean_latency_ms: number
  mean_visibility: number
}
export interface PatientReport {
  summary: string
  concerns: string[]
  suggestions: string[]
  source: 'llm' | 'template'
}
export interface PatientRisk {
  dropout_probability: number
  level: 'low' | 'medium' | 'high'
  model: string
  horizon_days: number
  factors: { feature: string; effect: number }[]
}
export interface Monitoring {
  shadow: {
    exercise_id: string
    model_version: string
    runs: number
    windows: number
    exercise_mismatch_rate: number
    fault_disagreement_per_window: number
    mean_latency_ms: number
    mean_visibility: number
  }[]
  visibility_drift: number | null
  chat_messages: number
  guardrail_hits: number
  mean_chat_latency_ms: number | null
}
export interface AlertItem {
  id: number
  patient_id: number
  kind: string
  detail: string
  created_at: string
}

export class ApiError extends Error {
  readonly status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

export const tokenStore = {
  get: () => localStorage.getItem(TOKEN_KEY),
  set: (t: string) => localStorage.setItem(TOKEN_KEY, t),
  clear: () => localStorage.removeItem(TOKEN_KEY),
}

let onUnauthorized: (() => void) | null = null
export function setUnauthorizedHandler(fn: () => void): void {
  onUnauthorized = fn
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers)
  const token = tokenStore.get()
  if (token) headers.set('Authorization', `Bearer ${token}`)
  if (init.body) headers.set('Content-Type', 'application/json')
  const res = await fetch(`${BASE}${path}`, { ...init, headers })
  if (res.status === 401 && token) onUnauthorized?.()
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = await res.json()
      detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, detail)
  }
  return res.json() as Promise<T>
}

export const api = {
  login: (phone: string, password: string) =>
    request<{ access_token: string; user: User }>('/auth/login', {
      method: 'POST',
      body: JSON.stringify({ phone, password }),
    }),
  me: () => request<User>('/auth/me'),
  todayPlan: () => request<TodayPlan>('/me/plan/today'),
  saveSession: (body: SessionPayload) =>
    request<SessionRecord>('/sessions', { method: 'POST', body: JSON.stringify(body) }),
  history: (limit = 30) => request<SessionRecord[]>(`/me/history?limit=${limit}`),
  adherence: (days = 30) => request<Adherence>(`/me/adherence?days=${days}`),
  chat: (message: string, pain?: number) =>
    request<ChatReply>('/ai/chat', { method: 'POST', body: JSON.stringify({ message, pain }) }),
  logShadow: (body: ShadowPayload) =>
    request<void>('/ai/shadow', { method: 'POST', body: JSON.stringify(body) }).catch(() => undefined),
  patientReport: (id: number) => request<PatientReport>(`/ai/physio/patients/${id}/report`),
  patientRisk: (id: number) => request<PatientRisk>(`/ai/physio/patients/${id}/risk`),
  monitoring: () => request<Monitoring>('/ai/physio/monitoring'),
  alerts: () => request<AlertItem[]>('/ai/physio/alerts'),
  physioPatients: () => request<PatientSummary[]>('/physio/patients'),
}
