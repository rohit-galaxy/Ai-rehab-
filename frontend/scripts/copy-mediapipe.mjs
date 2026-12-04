// Copies the MediaPipe WASM runtime into public/ so it is served from our own origin.
import { cpSync, existsSync, mkdirSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const src = resolve(root, 'node_modules/@mediapipe/tasks-vision/wasm')
const dest = resolve(root, 'public/mediapipe/wasm')

// onnxruntime-web WASM for the neural pose model worker (served from /ort/).
const ortSrc = resolve(root, 'node_modules/onnxruntime-web/dist')
if (existsSync(ortSrc)) {
  mkdirSync(resolve(root, 'public/ort'), { recursive: true })
  for (const f of ['ort-wasm-simd-threaded.wasm', 'ort-wasm-simd-threaded.mjs']) {
    if (existsSync(resolve(ortSrc, f))) cpSync(resolve(ortSrc, f), resolve(root, 'public/ort', f))
  }
}

if (!existsSync(src)) {
  console.warn('[copy-mediapipe] @mediapipe/tasks-vision not installed; skipping')
  process.exit(0)
}
mkdirSync(dest, { recursive: true })
cpSync(src, dest, { recursive: true })
console.log(`[copy-mediapipe] copied WASM runtime to ${dest}`)
