import { birdDog } from './definitions/birdDog'
import { gluteBridge } from './definitions/gluteBridge'
import { heelSlides } from './definitions/heelSlides'
import { hipAbduction } from './definitions/hipAbduction'
import { miniSquat } from './definitions/miniSquat'
import { shoulderAbduction } from './definitions/shoulderAbduction'
import { shoulderFlexion } from './definitions/shoulderFlexion'
import { straightLegRaise } from './definitions/straightLegRaise'
import type { ExerciseDef } from './types'

export const EXERCISES: ExerciseDef[] = [
  straightLegRaise,
  heelSlides,
  miniSquat,
  shoulderFlexion,
  shoulderAbduction,
  hipAbduction,
  gluteBridge,
  birdDog,
]

export const EXERCISES_BY_ID: Record<string, ExerciseDef> = Object.fromEntries(
  EXERCISES.map((e) => [e.id, e]),
)
