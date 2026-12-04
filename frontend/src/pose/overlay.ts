import { SKELETON_EDGES, type Landmarks } from './landmarks'

export type OverlayStatus = 'good' | 'bad' | 'neutral'

const COLORS: Record<OverlayStatus, string> = {
  good: '#22c55e',
  bad: '#ef4444',
  neutral: '#e2e8f0',
}

const MIN_VIS = 0.5

/**
 * Draws the skeleton in the status colour. Joints listed in `faultJoints`
 * are drawn larger in red so the patient can see exactly what to fix.
 */
export function drawSkeleton(
  ctx: CanvasRenderingContext2D,
  lms: Landmarks | null,
  status: OverlayStatus,
  faultJoints: readonly number[] = [],
): void {
  const { width, height } = ctx.canvas
  ctx.clearRect(0, 0, width, height)
  if (!lms) return

  const color = COLORS[status]
  ctx.lineWidth = Math.max(3, width / 160)
  ctx.lineCap = 'round'
  ctx.strokeStyle = color

  for (const [i, j] of SKELETON_EDGES) {
    const a = lms[i]
    const b = lms[j]
    if (!a || !b || (a.visibility ?? 1) < MIN_VIS || (b.visibility ?? 1) < MIN_VIS) continue
    ctx.beginPath()
    ctx.moveTo(a.x * width, a.y * height)
    ctx.lineTo(b.x * width, b.y * height)
    ctx.stroke()
  }

  const r = Math.max(4, width / 120)
  const faults = new Set(faultJoints)
  const drawn = new Set(SKELETON_EDGES.flat())
  for (const i of drawn) {
    const p = lms[i]
    if (!p || (p.visibility ?? 1) < MIN_VIS) continue
    const fault = faults.has(i)
    ctx.beginPath()
    ctx.fillStyle = fault ? COLORS.bad : color
    ctx.arc(p.x * width, p.y * height, fault ? r * 2 : r, 0, Math.PI * 2)
    ctx.fill()
  }
}
