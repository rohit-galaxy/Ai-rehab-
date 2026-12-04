import { cueText, type CueId } from './cues'

const AUDIO_BASE = '/audio/ta'
/** Minimum gap before the same cue may be spoken again. */
const SAME_CUE_COOLDOWN_MS = 4000
/** Cues that should interrupt whatever is playing. */
const URGENT: ReadonlySet<CueId> = new Set(['stop_if_pain', 'exercise_complete', 'session_complete'])

/**
 * Plays pre-generated Tamil MP3 cues. Falls back to the browser's Tamil
 * speech synthesis voice if a clip is missing, and stays silent otherwise.
 */
export class AudioCoach {
  private cache = new Map<CueId, HTMLAudioElement>()
  private current: HTMLAudioElement | null = null
  private lastPlayed = new Map<CueId, number>()
  private missing = new Set<CueId>()
  enabled = true

  preload(ids: readonly CueId[]): void {
    for (const id of ids) this.clip(id)
  }

  /** Must be called from a user gesture once so mobile browsers allow audio. */
  unlock(): void {
    const a = new Audio()
    a.muted = true
    a.play().catch(() => {})
    if ('speechSynthesis' in window) speechSynthesis.getVoices()
  }

  play(id: CueId): void {
    if (!this.enabled) return
    const now = Date.now()
    if (now - (this.lastPlayed.get(id) ?? 0) < SAME_CUE_COOLDOWN_MS) return
    const busy = this.current && !this.current.paused && !this.current.ended
    const isCount = id.startsWith('n') && /^n\d+$/.test(id)
    // Rep counts and urgent cues cut in; corrective cues wait for silence.
    if (busy && !URGENT.has(id) && !isCount) return
    this.lastPlayed.set(id, now)

    if (this.missing.has(id)) {
      this.speakFallback(id)
      return
    }
    this.current?.pause()
    const clip = this.clip(id)
    clip.currentTime = 0
    this.current = clip
    clip.play().catch(() => this.speakFallback(id))
  }

  stop(): void {
    this.current?.pause()
    if ('speechSynthesis' in window) speechSynthesis.cancel()
  }

  private clip(id: CueId): HTMLAudioElement {
    let a = this.cache.get(id)
    if (!a) {
      a = new Audio(`${AUDIO_BASE}/${id}.mp3`)
      a.preload = 'auto'
      a.addEventListener('error', () => this.missing.add(id), { once: true })
      this.cache.set(id, a)
    }
    return a
  }

  private speakFallback(id: CueId): void {
    if (!('speechSynthesis' in window)) return
    const voice = speechSynthesis.getVoices().find((v) => v.lang.toLowerCase().startsWith('ta'))
    if (!voice) return
    const u = new SpeechSynthesisUtterance(cueText(id, 'ta'))
    u.voice = voice
    u.lang = voice.lang
    speechSynthesis.cancel()
    speechSynthesis.speak(u)
  }
}

export const audioCoach = new AudioCoach()
