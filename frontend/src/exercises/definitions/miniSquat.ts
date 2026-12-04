import type { ExerciseDef } from '../types'

export const miniSquat: ExerciseDef = {
  id: 'mini_squat',
  nameEn: 'Mini Squat',
  nameTa: 'சிறு குந்துதல்',
  region: 'knee',
  view: 'side',
  side: 'auto',
  angles: {
    knee: { kind: 'joint', joints: ['hip', 'knee', 'ankle'] },
    trunk: { kind: 'vertical', from: 'shoulder', to: 'hip' },
  },
  rep: { angle: 'knee', start: 170, target: 140 },
  formRules: [
    { id: 'trunk_lean', fault: (a) => a.trunk > 35, cue: 'keep_back_straight', joints: ['shoulder', 'hip'] },
    { id: 'too_deep', fault: (a) => a.knee < 100, cue: 'not_too_deep', joints: ['knee'] },
  ],
  romCue: 'go_lower',
  holdSeconds: 2,
  targetReps: 10,
  sets: 2,
  instructionsEn:
    'Stand holding a chair or counter for support, feet hip-width apart. Bend both knees slightly as if starting to sit. Hold, then stand back up.',
  instructionsTa:
    'நாற்காலி அல்லது மேசையைப் பிடித்துக்கொண்டு, கால்களை இடுப்பு அகலத்திற்கு விரித்து நில்லுங்கள். உட்காரத் தொடங்குவது போல இரு முழங்கால்களையும் சிறிது மடக்குங்கள். பிடித்திருந்து, மீண்டும் நிமிர்ந்து நில்லுங்கள்.',
  placementEn: 'Place the camera at waist height, to your side, so your whole body is visible.',
  placementTa: 'கேமராவை இடுப்பு உயரத்தில், உங்கள் பக்கவாட்டில், முழு உடலும் தெரியும்படி வையுங்கள்.',
}
