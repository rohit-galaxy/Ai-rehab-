from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import Exercise, User
from app.schemas import ExerciseOut
from app.security import get_current_user

router = APIRouter(prefix="/exercises", tags=["exercises"])


@router.get("", response_model=list[ExerciseOut])
def list_exercises(db: Session = Depends(get_db), _: User = Depends(get_current_user)) -> list[Exercise]:
    return list(db.scalars(select(Exercise).order_by(Exercise.region, Exercise.id)))
