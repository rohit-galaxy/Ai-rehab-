import type { ExerciseDef } from '../types'

export const shoulderFlexion: ExerciseDef = {
  id: 'shoulder_flexion',
  nameEn: 'Shoulder Flexion',
  nameTa: 'தோள்பட்டை முன்புறம் தூக்குதல்',
  region: 'shoulder',
  view: 'side',
  side: 'auto',
  angles: {
    shoulder: { kind: 'joint', joints: ['hip', 'shoulder', 'elbow'] },
    elbow: { kind: 'joint', joints: ['shoulder', 'elbow', 'wrist'] },
    trunk: { kind: 'vertical', from: 'shoulder', to: 'hip' },
  },
  rep: { angle: 'shoulder', start: 20, target: 150 },
  formRules: [
    { id: 'elbow_bent', fault: (a) => a.elbow < 145, cue: 'keep_elbow_straight', joints: ['elbow'] },
    { id: 'trunk_lean', fault: (a) => a.trunk > 15, cue: 'dont_lean_back', joints: ['shoulder', 'hip'] },
  ],
  romCue: 'raise_arm_higher',
  holdSeconds: 2,
  targetReps: 10,
  sets: 2,
  instructionsEn:
    'Stand straight with your arm by your side, thumb pointing forward. Raise the arm straight in front of you as high as is comfortable. Hold, then lower slowly.',
  instructionsTa:
    'கையை பக்கவாட்டில் வைத்து, பெருவிரல் முன்புறம் பார்க்கும்படி நேராக நில்லுங்கள். கையை நேராக முன்புறமாக வசதியான உயரம் வரை தூக்குங்கள். பிடித்திருந்து, மெதுவாக இறக்குங்கள்.',
  placementEn: 'Place the camera at chest height, to your side, about 2 metres away.',
  placementTa: 'கேமராவை மார்பு உயரத்தில், உங்கள் பக்கவாட்டில், சுமார் 2 மீட்டர் தூரத்தில் வையுங்கள்.',
}
