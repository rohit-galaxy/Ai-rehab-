import { FilesetResolver, PoseLandmarker } from '@mediapipe/tasks-vision'
import type { Landmarks } from './landmarks'

export type ModelVariant = 'lite' | 'full'

const WASM_BASE = import.meta.env.VITE_MEDIAPIPE_WASM_BASE ?? '/mediapipe/wasm'
const MODEL_BASE =
  import.meta.env.VITE_POSE_MODEL_BASE ??
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker'

function modelUrl(variant: ModelVariant): string {
  return `${MODEL_BASE}/pose_landmarker_${variant}/float16/latest/pose_landmarker_${variant}.task`
}

/** Phones and low-core devices get the lite model to keep a usable frame rate. */
export function defaultVariant(): ModelVariant {
  const mobile = /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent)
  const cores = navigator.hardwareConcurrency ?? 4
  return mobile || cores <= 4 ? 'lite' : 'full'
}

export class PoseService {
  private landmarker: PoseLandmarker | null = null
  private lastTimestamp = -1

  async init(variant: ModelVariant = defaultVariant()): Promise<void> {
    const fileset = await FilesetResolver.forVisionTasks(WASM_BASE)
    const options = (delegate: 'GPU' | 'CPU') => ({
      baseOptions: { modelAssetPath: modelUrl(variant), delegate },
      runningMode: 'VIDEO' as const,
      numPoses: 1,
      minPoseDetectionConfidence: 0.5,
      minPosePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    })
    try {
      this.landmarker = await PoseLandmarker.createFromOptions(fileset, options('GPU'))
    } catch {
      this.landmarker = await PoseLandmarker.createFromOptions(fileset, options('CPU'))
    }
  }

  /** Returns landmarks of the first detected person, or null if none. */
  detect(video: HTMLVideoElement, timestampMs: number): Landmarks | null {
    if (!this.landmarker || video.readyState < 2) return null
    // detectForVideo requires strictly increasing timestamps.
    const ts = Math.max(timestampMs, this.lastTimestamp + 1)
    this.lastTimestamp = ts
    const result = this.landmarker.detectForVideo(video, ts)
    return result.landmarks[0] ?? null
  }

  close(): void {
    this.landmarker?.close()
    this.landmarker = null
  }
}
