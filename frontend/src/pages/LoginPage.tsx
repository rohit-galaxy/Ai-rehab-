import { useState, type FormEvent } from 'react'
import { useNavigate } from 'react-router-dom'
import { useAuth } from '../auth'

export function LoginPage() {
  const { login } = useAuth()
  const navigate = useNavigate()
  const [phone, setPhone] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  async function submit(e: FormEvent) {
    e.preventDefault()
    setBusy(true)
    setError(null)
    try {
      const user = await login(phone, password)
      navigate(user.role === 'physio' ? '/physio' : '/', { replace: true })
    } catch {
      setError('தொலைபேசி எண் அல்லது கடவுச்சொல் தவறு / Invalid phone or password')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="flex min-h-full items-center justify-center p-6">
      <form onSubmit={submit} className="w-full max-w-sm space-y-4 rounded-3xl bg-white p-8 shadow">
        <div className="text-center">
          <div className="text-5xl">🦵</div>
          <h1 className="mt-2 text-2xl font-bold text-teal-800">AI பயிற்சி உதவியாளர்</h1>
          <p className="text-sm text-slate-500">AI Rehab Exercise Coach</p>
        </div>
        <label className="block">
          <span className="text-sm font-medium">தொலைபேசி எண் / Phone</span>
          <input
            inputMode="tel"
            autoComplete="tel"
            value={phone}
            onChange={(e) => setPhone(e.target.value)}
            className="mt-1 w-full rounded-xl border border-slate-300 px-4 py-3 text-lg"
            required
          />
        </label>
        <label className="block">
          <span className="text-sm font-medium">கடவுச்சொல் / Password</span>
          <input
            type="password"
            autoComplete="current-password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            className="mt-1 w-full rounded-xl border border-slate-300 px-4 py-3 text-lg"
            required
          />
        </label>
        {error && <p className="text-sm text-red-600">{error}</p>}
        <button
          disabled={busy}
          className="w-full rounded-xl bg-teal-700 py-3 text-lg font-semibold text-white disabled:opacity-50"
        >
          உள்நுழை / Login
        </button>
        <p className="text-center text-xs text-slate-400">
          இது பயிற்சி உதவி மட்டுமே; மருத்துவ சாதனம் அல்ல.
          <br />A coaching aid, not a medical device.
        </p>
      </form>
    </div>
  )
}
