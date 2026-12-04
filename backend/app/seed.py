"""Idempotent seed: exercise catalogue plus a demo physiotherapist and patient.

Run with `python -m app.seed`.
"""

from datetime import date, time, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import SessionLocal
from app.models import Assignment, Exercise, PatientProfile, Role, User
from app.security import hash_password

# Keep ids and defaults in sync with frontend/src/exercises/definitions/*.
EXERCISES = [
    ("straight_leg_raise", "Straight Leg Raise", "நேரான கால் தூக்குதல்", "knee", {"start": 175, "target": 145, "holdSeconds": 3}),
    ("heel_slides", "Heel Slides", "குதிகால் சறுக்குதல்", "knee", {"start": 170, "target": 100, "holdSeconds": 2}),
    ("mini_squat", "Mini Squat", "சிறு குந்துதல்", "knee", {"start": 170, "target": 140, "holdSeconds": 2}),
    ("shoulder_flexion", "Shoulder Flexion", "தோள்பட்டை முன்புறம் தூக்குதல்", "shoulder", {"start": 20, "target": 150, "holdSeconds": 2}),
    ("shoulder_abduction", "Shoulder Abduction", "தோள்பட்டை பக்கவாட்டில் தூக்குதல்", "shoulder", {"start": 20, "target": 90, "holdSeconds": 2}),
    ("hip_abduction", "Standing Hip Abduction", "நின்றபடி இடுப்பு பக்கவாட்டு கால் தூக்குதல்", "hip", {"start": 3, "target": 25, "holdSeconds": 2}),
    ("glute_bridge", "Glute Bridge", "இடுப்பு பாலம்", "hip", {"start": 130, "target": 165, "holdSeconds": 3}),
    ("bird_dog", "Bird Dog", "பறவை-நாய் பயிற்சி", "back", {"start": 95, "target": 160, "holdSeconds": 3}),
]

DEMO_PHYSIO = {"name": "Dr. Kavitha (Physio)", "phone": "9000000001", "password": "physio123"}
DEMO_PATIENT = {"name": "Murugan", "phone": "9000000002", "password": "patient123"}
DEMO_PROGRAM = [("straight_leg_raise", 2, 10), ("heel_slides", 2, 10), ("mini_squat", 2, 8)]


def seed_exercises(db: Session) -> None:
    for ex_id, name_en, name_ta, region, params in EXERCISES:
        ex = db.get(Exercise, ex_id)
        if ex is None:
            db.add(Exercise(id=ex_id, name_en=name_en, name_ta=name_ta, region=region, default_params=params))
        else:
            ex.name_en, ex.name_ta, ex.region, ex.default_params = name_en, name_ta, region, params


def get_or_create_user(db: Session, role: Role, name: str, phone: str, password: str) -> User:
    user = db.scalar(select(User).where(User.phone == phone))
    if user is None:
        user = User(role=role, name=name, phone=phone, password_hash=hash_password(password))
        db.add(user)
        db.flush()
    return user


def seed_demo(db: Session) -> None:
    physio = get_or_create_user(db, Role.physio, **DEMO_PHYSIO)
    patient = get_or_create_user(db, Role.patient, **DEMO_PATIENT)
    if db.get(PatientProfile, patient.id) is None:
        db.add(
            PatientProfile(
                user_id=patient.id,
                physio_id=physio.id,
                surgery_type="Total knee replacement (right)",
                surgery_date=date.today() - timedelta(days=14),
                reminder_time=time(8, 0),
            )
        )
    has_program = db.scalar(select(Assignment.id).where(Assignment.patient_id == patient.id).limit(1))
    if not has_program:
        for pos, (ex_id, sets, reps) in enumerate(DEMO_PROGRAM):
            db.add(Assignment(patient_id=patient.id, exercise_id=ex_id, sets=sets, reps=reps, position=pos))


def run() -> None:
    with SessionLocal() as db:
        seed_exercises(db)
        db.flush()
        from app.config import get_settings

        s = get_settings()
        demo = s.env == "dev" or s.seed_demo
        if demo:
            seed_demo(db)
        db.commit()
        from app.ai import rag

        print(f"Indexed {rag.ingest(db)} guidance chunks")
    print("Seed complete." + (" Demo logins: patient 9000000002/patient123, physio 9000000001/physio123" if demo else " Demo users skipped."))


if __name__ == "__main__":
    run()
