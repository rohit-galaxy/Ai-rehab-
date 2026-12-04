/// <reference lib="webworker" />
import * as ort from 'onnxruntime-web'
import { normalizeWindow, type ModelMeta } from './poseSchema'
import type { Point } from '../pose/landmarks'

export type WorkerIn =
  | { type: 'init'; base: string }
  | { type: 'infer'; id: number; frames: Point[][]; aspect: number }

export interface Prediction {
  phase: Float32Array // window x phases, last frame is at the end
  exercise: Float32Array
  score: number
  faults: Float32Array
  latencyMs: number
}
export type WorkerOut =
  | { type: 'ready'; meta: ModelMeta }
  | { type: 'result'; id: number; pred: Prediction }
  | { type: 'error'; message: string }

let session: ort.InferenceSession | null = null
let meta: ModelMeta | null = null

self.onmessage = async (e: MessageEvent<WorkerIn>) => {
  const msg = e.data
  try {
    if (msg.type === 'init') {
      meta = (await (await fetch(`${msg.base}/pose_model.json`)).json()) as ModelMeta
      ort.env.wasm.wasmPaths = '/ort/'
      ort.env.wasm.numThreads = 1
      session = await ort.InferenceSession.create(`${msg.base}/pose_model.int8.onnx`, { executionProviders: ['wasm'] })
      self.postMessage({ type: 'ready', meta } satisfies WorkerOut)
    } else if (session && meta) {
      const t0 = performance.now()
      const data = normalizeWindow(msg.frames, msg.aspect, meta.body_joints)
      const input = new ort.Tensor('float32', data, [1, meta.window, meta.body_joints.length, 4])
      const out = await session.run({ pose: input })
      const pred: Prediction = {
        phase: out.phase.data as Float32Array,
        exercise: out.exercise.data as Float32Array,
        score: (out.score.data as Float32Array)[0],
        faults: out.faults.data as Float32Array,
        latencyMs: performance.now() - t0,
      }
      self.postMessage({ type: 'result', id: msg.id, pred } satisfies WorkerOut)
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: String(err) } satisfies WorkerOut)
  }
}
