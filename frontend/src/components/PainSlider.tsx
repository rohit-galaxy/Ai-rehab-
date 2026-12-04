interface Props {
  value: number
  onChange: (v: number) => void
  labelTa: string
  labelEn: string
}

const FACES = ['😀', '🙂', '🙂', '😐', '😐', '😕', '😟', '😣', '😖', '😫', '😭']

function painColor(v: number): string {
  if (v <= 3) return 'text-green-600'
  if (v <= 6) return 'text-amber-600'
  return 'text-red-600'
}

export function PainSlider({ value, onChange, labelTa, labelEn }: Props) {
  return (
    <div className="rounded-2xl bg-white p-5 shadow-sm">
      <p className="text-lg font-semibold">{labelTa}</p>
      <p className="mb-4 text-sm text-slate-500">{labelEn}</p>
      <div className="flex items-center gap-4">
        <span className="text-5xl" aria-hidden>
          {FACES[value]}
        </span>
        <span className={`text-5xl font-bold tabular-nums ${painColor(value)}`}>{value}</span>
        <span className="text-slate-400">/ 10</span>
      </div>
      <input
        type="range"
        min={0}
        max={10}
        step={1}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="mt-4 h-3 w-full accent-teal-700"
        aria-label={labelEn}
      />
      <div className="flex justify-between text-xs text-slate-500">
        <span>வலி இல்லை / No pain</span>
        <span>கடுமையான வலி / Worst pain</span>
      </div>
    </div>
  )
}
