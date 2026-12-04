import type { ExerciseDef } from '../types'

export const gluteBridge: ExerciseDef = {
  id: 'glute_bridge',
  nameEn: 'Glute Bridge',
  nameTa: 'இடுப்பு பாலம்',
  region: 'hip',
  view: 'side',
  side: 'auto',
  angles: {
    hip: { kind: 'joint', joints: ['shoulder', 'hip', 'knee'] },
    knee: { kind: 'joint', joints: ['hip', 'knee', 'ankle'] },
  },
  rep: { angle: 'hip', start: 130, target: 165 },
  formRules: [
    { id: 'feet_too_far', fault: (a) => a.knee > 130, cue: 'bend_more', joints: ['knee', 'ankle'] },
  ],
  romCue: 'lift_hips_higher',
  holdSeconds: 3,
  targetReps: 10,
  sets: 2,
  instructionsEn:
    'Lie on your back with both knees bent and feet flat. Squeeze your buttocks and lift your hips until your body is in a straight line from shoulders to knees. Hold, then lower slowly.',
  instructionsTa:
    'இரு முழங்கால்களையும் மடக்கி, பாதங்களை தரையில் வைத்து மல்லாந்து படுங்கள். பிட்டத்தை இறுக்கி, தோள்பட்டை முதல் முழங்கால் வரை நேர்கோடாக வரும்வரை இடுப்பை தூக்குங்கள். பிடித்திருந்து, மெதுவாக இறக்குங்கள்.',
  placementEn: 'Place the camera at floor or bed height, to your side, about 2 metres away.',
  placementTa: 'கேமராவை தரை அல்லது படுக்கை உயரத்தில், உங்கள் பக்கவாட்டில், சுமார் 2 மீட்டர் தூரத்தில் வையுங்கள்.',
}
