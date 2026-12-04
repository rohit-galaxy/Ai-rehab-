import { jointIndex } from '../../pose/landmarks'
import type { ExerciseDef } from '../types'

/** Normalised image height the heel may rise above hip level before it counts as lifted. */
const HEEL_LIFT_TOLERANCE = 0.06

export const heelSlides: ExerciseDef = {
  id: 'heel_slides',
  nameEn: 'Heel Slides',
  nameTa: 'குதிகால் சறுக்குதல்',
  region: 'knee',
  view: 'side',
  side: 'auto',
  angles: {
    knee: { kind: 'joint', joints: ['hip', 'knee', 'ankle'] },
  },
  rep: { angle: 'knee', start: 170, target: 100 },
  formRules: [
    {
      id: 'heel_lifted',
      fault: (_a, { lms, side }) =>
        lms[jointIndex('ankle', side)].y < lms[jointIndex('hip', side)].y - HEEL_LIFT_TOLERANCE,
      cue: 'keep_heel_on_bed',
      joints: ['ankle', 'heel'],
    },
  ],
  romCue: 'bend_more',
  holdSeconds: 2,
  targetReps: 10,
  sets: 2,
  instructionsEn:
    'Lie on your back with legs straight. Slowly slide the heel of the operated leg towards your buttock, keeping it on the bed. Hold, then slide back.',
  instructionsTa:
    'கால்களை நேராக வைத்து மல்லாந்து படுங்கள். அறுவை சிகிச்சை செய்த காலின் குதிகாலை படுக்கையிலேயே வைத்து மெதுவாக பின்புறம் நோக்கி சறுக்குங்கள். பிடித்திருந்து, மீண்டும் நீட்டுங்கள்.',
  placementEn: 'Place the camera at bed height, to your side, about 2 metres away.',
  placementTa: 'கேமராவை படுக்கை உயரத்தில், உங்கள் பக்கவாட்டில், சுமார் 2 மீட்டர் தூரத்தில் வையுங்கள்.',
}
