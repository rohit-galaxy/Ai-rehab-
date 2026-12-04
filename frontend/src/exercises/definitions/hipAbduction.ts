import type { ExerciseDef } from '../types'

export const hipAbduction: ExerciseDef = {
  id: 'hip_abduction',
  nameEn: 'Standing Hip Abduction',
  nameTa: 'நின்றபடி இடுப்பு பக்கவாட்டு கால் தூக்குதல்',
  region: 'hip',
  view: 'front',
  side: 'auto',
  angles: {
    leg: { kind: 'vertical', from: 'hip', to: 'ankle' },
    knee: { kind: 'joint', joints: ['hip', 'knee', 'ankle'] },
    trunk: { kind: 'vertical', from: 'shoulder', to: 'hip' },
  },
  rep: { angle: 'leg', start: 3, target: 25 },
  formRules: [
    { id: 'knee_bent', fault: (a) => a.knee < 160, cue: 'keep_knee_straight', joints: ['knee'] },
    { id: 'trunk_lean', fault: (a) => a.trunk > 15, cue: 'keep_body_straight', joints: ['shoulder', 'hip'] },
  ],
  romCue: 'move_leg_out',
  holdSeconds: 2,
  targetReps: 10,
  sets: 2,
  instructionsEn:
    'Stand facing the camera holding a chair for support. Keep your body upright and move the operated leg out to the side with the knee straight. Hold, then bring it back.',
  instructionsTa:
    'நாற்காலியைப் பிடித்துக்கொண்டு கேமராவைப் பார்த்து நில்லுங்கள். உடலை நேராக வைத்து, முழங்காலை மடக்காமல் அறுவை சிகிச்சை செய்த காலை பக்கவாட்டில் நகர்த்துங்கள். பிடித்திருந்து, மீண்டும் கொண்டு வாருங்கள்.',
  placementEn: 'Place the camera at waist height, directly in front of you, so your whole body is visible.',
  placementTa: 'கேமராவை இடுப்பு உயரத்தில், உங்களுக்கு நேர் முன்னால், முழு உடலும் தெரியும்படி வையுங்கள்.',
}
