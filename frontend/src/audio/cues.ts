import cues from './tamil_cues.json'

export type CueId = keyof typeof cues

export const CUES: Record<CueId, { ta: string; en: string }> = cues

export function cueText(id: CueId, lang: 'ta' | 'en' = 'ta'): string {
  return CUES[id][lang]
}
