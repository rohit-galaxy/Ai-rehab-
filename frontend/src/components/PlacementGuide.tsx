import type { ExerciseDef } from '../exercises/types'

interface Props {
  def: ExerciseDef
  index: number
  total: number
  onStart: () => void
  onSkip: () => void
}

function CameraDiagram({ view }: { view: ExerciseDef['view'] }) {
  // Top-down sketch: person in the centre, camera either in front or to the side.
  const cam = view === 'front' ? { x: 100, y: 150 } : { x: 175, y: 70 }
  return (
    <svg viewBox="0 0 200 170" className="mx-auto h-40 w-48" aria-hidden>
      <rect x="1" y="1" width="198" height="168" rx="12" className="fill-white stroke-slate-300" />
      <circle cx="100" cy="70" r="14" className="fill-teal-600" />
      <rect x="80" y="86" width="40" height="8" rx="4" className="fill-teal-600" />
      <line
        x1={cam.x}
        y1={cam.y}
        x2="100"
        y2="78"
        strokeDasharray="5 4"
        className="stroke-slate-400"
        strokeWidth="2"
      />
      <rect x={cam.x - 12} y={cam.y - 8} width="24" height="16" rx="3" className="fill-slate-800" />
      <circle cx={cam.x} cy={cam.y} r="4" className="fill-sky-400" />
    </svg>
  )
}

export function PlacementGuide({ def, index, total, onStart, onSkip }: Props) {
  return (
    <div className="mx-auto flex max-w-xl flex-col gap-5 p-6">
      <p className="text-sm text-slate-500">
        பயிற்சி {index + 1} / {total}
      </p>
      <div>
        <h2 className="text-3xl font-bold text-teal-800">{def.nameTa}</h2>
        <p className="text-lg text-slate-600">{def.nameEn}</p>
      </div>

      <section className="rounded-2xl bg-white p-5 shadow-sm">
        <h3 className="mb-2 font-semibold">📷 கேமரா வைக்கும் இடம் / Camera placement</h3>
        <CameraDiagram view={def.view} />
        <p className="mt-3 text-lg">{def.placementTa}</p>
        <p className="text-sm text-slate-500">{def.placementEn}</p>
      </section>

      <section className="rounded-2xl bg-white p-5 shadow-sm">
        <h3 className="mb-2 font-semibold">எப்படி செய்வது / How to do it</h3>
        <p className="text-lg">{def.instructionsTa}</p>
        <p className="mt-2 text-sm text-slate-500">{def.instructionsEn}</p>
      </section>

      <p className="rounded-xl bg-amber-50 p-3 text-amber-900">
        ⚠️ வலி அதிகமானால் உடனே நிறுத்துங்கள். Stop immediately if the pain increases.
      </p>

      <div className="flex gap-3">
        <button
          onClick={onStart}
          className="flex-1 rounded-2xl bg-teal-700 py-4 text-xl font-semibold text-white active:bg-teal-800"
        >
          தொடங்கு / Start
        </button>
        <button onClick={onSkip} className="rounded-2xl border border-slate-300 px-5 py-4 text-slate-600">
          தவிர் / Skip
        </button>
      </div>
    </div>
  )
}
