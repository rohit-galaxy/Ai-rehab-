import { useEffect, useState, type ReactNode } from 'react'
import { BrowserRouter, Navigate, NavLink, Outlet, Route, Routes } from 'react-router-dom'
import { AuthProvider, useAuth } from './auth'
import { HistoryPage } from './pages/HistoryPage'
import { LoginPage } from './pages/LoginPage'
import { MonitoringPage } from './pages/MonitoringPage'
import { PhysioPage } from './pages/PhysioPage'
import { SessionPage } from './pages/SessionPage'
import { TodayPage } from './pages/TodayPage'

const TV_KEY = 'rehab.tvMode'

function RequireRole({ role, children }: { role: 'patient' | 'physio'; children: ReactNode }) {
  const { user, loading } = useAuth()
  if (loading) return <p className="p-6 text-slate-500">ஏற்றுகிறது… / Loading…</p>
  if (!user) return <Navigate to="/login" replace />
  if (user.role !== role) return <Navigate to={user.role === 'physio' ? '/physio' : '/'} replace />
  return <>{children}</>
}

function Layout() {
  const { user, logout } = useAuth()
  const [tv, setTv] = useState(() => localStorage.getItem(TV_KEY) === '1')

  useEffect(() => {
    document.documentElement.classList.toggle('tv-mode', tv)
    localStorage.setItem(TV_KEY, tv ? '1' : '0')
  }, [tv])

  const link = ({ isActive }: { isActive: boolean }) =>
    `rounded-lg px-3 py-2 ${isActive ? 'bg-teal-100 text-teal-900' : 'text-slate-600'}`

  return (
    <div className="flex min-h-full flex-col">
      <nav className="flex items-center gap-1 border-b bg-white px-4 py-2 text-sm">
        <span className="mr-auto font-bold text-teal-800">AI Rehab</span>
        {user?.role === 'physio' && (
          <NavLink to="/physio/monitoring" className={link}>
            AI
          </NavLink>
        )}
        {user?.role === 'patient' && (
          <>
            <NavLink to="/" end className={link}>
              இன்று
            </NavLink>
            <NavLink to="/history" className={link}>
              வரலாறு
            </NavLink>
          </>
        )}
        <button onClick={() => setTv((v) => !v)} className="rounded-lg px-3 py-2 text-slate-600" title="TV mode">
          📺
        </button>
        <button onClick={logout} className="rounded-lg px-3 py-2 text-slate-600">
          வெளியேறு
        </button>
      </nav>
      <main className="flex-1">
        <Outlet />
      </main>
    </div>
  )
}

export default function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <Routes>
          <Route path="/login" element={<LoginPage />} />
          <Route element={<Layout />}>
            <Route path="/" element={<RequireRole role="patient"><TodayPage /></RequireRole>} />
            <Route path="/session" element={<RequireRole role="patient"><SessionPage /></RequireRole>} />
            <Route path="/history" element={<RequireRole role="patient"><HistoryPage /></RequireRole>} />
            <Route path="/physio/monitoring" element={<RequireRole role="physio"><MonitoringPage /></RequireRole>} />
            <Route path="/physio" element={<RequireRole role="physio"><PhysioPage /></RequireRole>} />
          </Route>
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </BrowserRouter>
    </AuthProvider>
  )
}
