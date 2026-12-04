import { angleAt } from '../../pose/geometry'
import { jointIndex, type Side } from '../../pose/landmarks'
import type { ExerciseDef } from '../types'

const opposite = (s: Side): Side => (s === 'left' ? 'right' : 'left')

/**
 * Cat-cow is mostly spinal curvature, which pose landmarks can't see, so the
 * back program uses bird dog: measurable via hip and shoulder angles.
 */
export const birdDog: ExerciseDef = {
  id: 'bird_dog',
  nameEn: 'Bird Dog',
  nameTa: 'பறவை-நாய் பயிற்சி',
  region: 'back',
  view: 'side',
  side: 'auto',
  angles: {
    hip: { kind: 'joint', joints: ['shoulder', 'hip', 'knee'] },
    knee: { kind: 'joint', joints: ['hip', 'knee', 'ankle'] },
  },
  rep: { angle: 'hip', start: 95, target: 160 },
  formRules: [
    { id: 'knee_bent', fault: (a) => a.knee < 150, cue: 'extend_leg', joints: ['knee'] },
    {
      id: 'arm_not_raised',
      phases: ['hold'],
      fault: (_a, { lms, side, aspect }) => {
        const o = opposite(side)
        const arm = angleAt(
          lms[jointIndex('hip', o)],
          lms[jointIndex('shoulder', o)],
          lms[jointIndex('elbow', o)],
          aspect,
        )
        return arm < 140
      },
      cue: 'raise_opposite_arm',
      joints: ['shoulder'],
    },
  ],
  romCue: 'extend_leg',
  holdSeconds: 3,
  targetReps: 8,
  sets: 2,
  instructionsEn:
    'Get on your hands and knees. Keeping your back flat, stretch one leg straight back and the opposite arm straight forward. Hold, then return and switch sides.',
  instructionsTa:
    'கைகள் மற்றும் முழங்கால்களில் நில்லுங்கள். முதுகை சமமாக வைத்து, ஒரு காலை பின்னால் நேராகவும் எதிர் கையை முன்னால் நேராகவும் நீட்டுங்கள். பிடித்திருந்து, திரும்பி வந்து பக்கம் மாற்றுங்கள்.',
  placementEn: 'Place the camera at floor level, to your side, about 2 metres away.',
  placementTa: 'கேமராவை தரை மட்டத்தில், உங்கள் பக்கவாட்டில், சுமார் 2 மீட்டர் தூரத்தில் வையுங்கள்.',
}
