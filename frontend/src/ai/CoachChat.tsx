import { useState } from 'react'
import { api, type ChatReply } from '../api'

interface Turn {
  from: 'me' | 'coach'
  text: string
  meta?: ChatReply
}

export function CoachChat() {
  const [turns, setTurns] = useState<Turn[]>([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)

  const send = async () => {
    const text = input.trim()
    if (!text || busy) return
    setInput('')
    setBusy(true)
    setTurns((t) => [...t, { from: 'me', text }])
    try {
      const r = await api.chat(text)
      setTurns((t) => [...t, { from: 'coach', text: r.reply, meta: r }])
    } catch {
      setTurns((t) => [...t, { from: 'coach', text: 'கோச் இப்போது கிடைக்கவில்லை. / Coach is unavailable right now.' }])
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="rounded-2xl bg-white p-4 shadow-sm" aria-label="Coach chat">
      <h2 className="mb-2 text-lg font-semibold text-teal-800">கோச்சிடம் கேளுங்கள் / Ask your coach</h2>
      <div className="mb-3 max-h-72 space-y-2 overflow-y-auto" aria-live="polite">
        {turns.map((t, i) => (
          <div
            key={i}
            className={`rounded-xl px-3 py-2 text-sm ${
              t.meta?.guardrail ? 'bg-red-100 text-red-900' : t.from === 'me' ? 'ml-8 bg-teal-50' : 'mr-8 bg-slate-100'
            }`}
          >
            {t.text}
            {t.meta && t.meta.sources.length > 0 && (
              <p className="mt-1 text-xs text-slate-500">Source: {t.meta.sources.join(', ')}</p>
            )}
          </div>
        ))}
        {busy && <p className="animate-pulse text-sm text-slate-500">…</p>}
      </div>
      <form
        className="flex gap-2"
        onSubmit={(e) => {
          e.preventDefault()
          void send()
        }}
      >
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          maxLength={1000}
          className="flex-1 rounded-lg border px-3 py-2"
          placeholder="கேள்வியை எழுதுங்கள்… / Type a question…"
        />
        <button disabled={busy} className="rounded-lg bg-teal-700 px-4 py-2 text-white disabled:opacity-50">
          அனுப்பு
        </button>
      </form>
      <p className="mt-2 text-xs text-slate-400">AI guidance only; it cannot diagnose. For emergencies call 112.</p>
    </section>
  )
}
