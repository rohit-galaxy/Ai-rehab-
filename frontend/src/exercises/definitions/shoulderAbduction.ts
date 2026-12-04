import type { ExerciseDef } from '../types'

export const shoulderAbduction: ExerciseDef = {
  id: 'shoulder_abduction',
  nameEn: 'Shoulder Abduction',
  nameTa: 'தோள்பட்டை பக்கவாட்டில் தூக்குதல்',
  region: 'shoulder',
  view: 'front',
  side: 'auto',
  angles: {
    shoulder: { kind: 'joint', joints: ['hip', 'shoulder', 'elbow'] },
    elbow: { kind: 'joint', joints: ['shoulder', 'elbow', 'wrist'] },
    trunk: { kind: 'vertical', from: 'shoulder', to: 'hip' },
  },
  rep: { angle: 'shoulder', start: 20, target: 90 },
  formRules: [
    { id: 'elbow_bent', fault: (a) => a.elbow < 145, cue: 'keep_elbow_straight', joints: ['elbow'] },
    { id: 'trunk_lean', fault: (a) => a.trunk > 12, cue: 'keep_body_straight', joints: ['shoulder', 'hip'] },
  ],
  romCue: 'raise_arm_higher',
  holdSeconds: 2,
  targetReps: 10,
  sets: 2,
  instructionsEn:
    'Stand facing the camera with arms by your sides. Raise the arm out to the side up to shoulder level, keeping the elbow straight. Hold, then lower slowly.',
  instructionsTa:
    'கைகளை பக்கவாட்டில் வைத்து கேமராவைப் பார்த்து நில்லுங்கள். முழங்கையை நேராக வைத்து, கையை பக்கவாட்டில் தோள்பட்டை உயரம் வரை தூக்குங்கள். பிடித்திருந்து, மெதுவாக இறக்குங்கள்.',
  placementEn: 'Place the camera at chest height, directly in front of you, about 2 metres away.',
  placementTa: 'கேமராவை மார்பு உயரத்தில், உங்களுக்கு நேர் முன்னால், சுமார் 2 மீட்டர் தூரத்தில் வையுங்கள்.',
}
