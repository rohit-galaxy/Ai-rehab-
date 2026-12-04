import { useEffect, useRef, useState } from 'react'
import { PoseService } from './poseService'

let shared: Promise<PoseService> | null = null

/** Loads the pose model once per page and reuses it across exercises. */
export function usePoseService(): { pose: PoseService | null; error: string | null } {
  const [pose, setPose] = useState<PoseService | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    if (!shared) {
      const svc = new PoseService()
      shared = svc.init().then(() => svc)
      shared.catch(() => {
        shared = null
      })
    }
    shared
      .then((svc) => !cancelled && setPose(svc))
      .catch((e: unknown) => !cancelled && setError(String(e)))
    return () => {
      cancelled = true
    }
  }, [])

  return { pose, error }
}

export type FacingMode = 'user' | 'environment'

export function useCamera(facing: FacingMode) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const [ready, setReady] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let stream: MediaStream | null = null
    let cancelled = false
    navigator.mediaDevices
      ?.getUserMedia({
        video: { facingMode: facing, width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      })
      .then(async (s) => {
        if (cancelled) {
          s.getTracks().forEach((t) => t.stop())
          return
        }
        stream = s
        const v = videoRef.current
        if (!v) return
        v.srcObject = s
        await v.play()
        setReady(true)
        setError(null)
      })
      .catch((e: unknown) => setError(e instanceof Error ? e.message : String(e)))
    return () => {
      cancelled = true
      stream?.getTracks().forEach((t) => t.stop())
    }
  }, [facing])

  const insecure = typeof navigator !== 'undefined' && !navigator.mediaDevices
  return { videoRef, ready, error: insecure ? 'Camera requires HTTPS or localhost' : error }
}
