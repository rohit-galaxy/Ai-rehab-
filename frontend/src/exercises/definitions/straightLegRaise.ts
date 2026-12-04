import type { ExerciseDef } from '../types'

export const straightLegRaise: ExerciseDef = {
  id: 'straight_leg_raise',
  nameEn: 'Straight Leg Raise',
  nameTa: 'நேரான கால் தூக்குதல்',
  region: 'knee',
  view: 'side',
  side: 'auto',
  angles: {
    hip: { kind: 'joint', joints: ['shoulder', 'hip', 'knee'] },
    knee: { kind: 'joint', joints: ['hip', 'knee', 'ankle'] },
  },
  rep: { angle: 'hip', start: 175, target: 145 },
  formRules: [
    { id: 'knee_bent', fault: (a) => a.knee < 160, cue: 'keep_knee_straight', joints: ['knee'] },
  ],
  romCue: 'lift_higher',
  holdSeconds: 3,
  targetReps: 10,
  sets: 2,
  instructionsEn:
    'Lie on your back. Bend the other knee. Tighten the thigh of the operated leg and lift it straight up to the height of the bent knee. Hold, then lower slowly.',
  instructionsTa:
    'மல்லாந்து படுங்கள். மற்ற காலை மடக்குங்கள். அறுவை சிகிச்சை செய்த காலின் தொடையை இறுக்கி, நேராக மடக்கிய முழங்கால் உயரம் வரை தூக்குங்கள். பிடித்திருந்து, மெதுவாக இறக்குங்கள்.',
  placementEn: 'Place the camera at bed height, to your side, about 2 metres away.',
  placementTa: 'கேமராவை படுக்கை உயரத்தில், உங்கள் பக்கவாட்டில், சுமார் 2 மீட்டர் தூரத்தில் வையுங்கள்.',
}
