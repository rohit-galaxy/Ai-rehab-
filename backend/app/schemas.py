from datetime import date, datetime, timezone
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator


def _as_utc(dt: datetime) -> datetime:
    # SQLite drops tzinfo on read; stored values are always UTC.
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


UTCDateTime = Annotated[datetime, AfterValidator(_as_utc)]


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class LoginIn(BaseModel):
    phone: str = Field(min_length=6, max_length=20)
    password: str = Field(min_length=1, max_length=128)


class UserOut(ORM):
    id: int
    role: str
    name: str
    phone: str
    language: str


class TokenOut(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    user: UserOut


class ExerciseOut(ORM):
    id: str
    name_en: str
    name_ta: str
    region: str
    default_params: dict


class PlanItem(BaseModel):
    assignment_id: int
    exercise_id: str
    name_en: str
    name_ta: str
    region: str
    sets: int
    reps: int
    params: dict


class TodayPlanOut(BaseModel):
    date: date
    exercises: list[PlanItem]
    completed_today: bool
    sessions_today: int


class SessionExerciseIn(BaseModel):
    exercise_id: str
    side: Literal["left", "right"] | None = None
    reps_done: int = Field(ge=0, le=1000)
    reps_correct: int = Field(ge=0, le=1000)
    sets_done: int = Field(ge=0, le=50)
    form_score: float = Field(ge=0, le=100)
    max_progress: float = Field(default=0, ge=-10, le=10)
    error_counts: dict[str, int] = Field(default_factory=dict)


class SessionIn(BaseModel):
    started_at: datetime
    ended_at: datetime | None = None
    pain_before: int | None = Field(default=None, ge=0, le=10)
    pain_after: int | None = Field(default=None, ge=0, le=10)
    exercises: list[SessionExerciseIn] = Field(max_length=50)


class SessionExerciseOut(ORM):
    exercise_id: str
    side: str | None
    reps_done: int
    reps_correct: int
    sets_done: int
    form_score: float
    max_progress: float
    error_counts: dict


class SessionOut(ORM):
    id: int
    started_at: UTCDateTime
    ended_at: UTCDateTime | None
    session_date: date
    completed: bool
    pain_before: int | None
    pain_after: int | None
    exercises: list[SessionExerciseOut]


DayStatus = Literal["done", "partial", "missed"]


class AdherenceDay(BaseModel):
    date: date
    status: DayStatus


class PainPoint(BaseModel):
    date: date
    pain_before: int | None
    pain_after: int | None


class AdherenceOut(BaseModel):
    days: int
    eligible_days: int
    completed_days: int
    adherence_pct: float
    current_streak: int
    missed_in_a_row: int
    calendar: list[AdherenceDay]
    pain: list[PainPoint]
    pain_rising: bool
    avg_form_score: float | None


class PatientSummaryOut(BaseModel):
    id: int
    name: str
    phone: str
    surgery_type: str | None
    adherence_pct: float
    missed_in_a_row: int
    last_pain: int | None
    pain_rising: bool


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    pain: int | None = Field(default=None, ge=0, le=10)


class ChatOut(BaseModel):
    reply: str
    sources: list[str]
    guardrail: str | None
    latency_ms: float


class ShadowStatsIn(BaseModel):
    exercise_id: str = Field(min_length=1, max_length=64)
    model_version: str = Field(max_length=80)
    windows: int = Field(ge=0, le=100000)
    exercise_mismatch: int = Field(ge=0, le=100000)
    fault_disagreements: dict[str, int] = Field(default_factory=dict)
    mean_score: float = Field(default=0, ge=0, le=1)
    mean_latency_ms: float = Field(default=0, ge=0, le=60000)
    mean_visibility: float = Field(default=0, ge=0, le=1)

    @field_validator("fault_disagreements")
    @classmethod
    def _cap_faults(cls, v: dict[str, int]) -> dict[str, int]:
        if len(v) > 16 or any(len(k) > 40 or not 0 <= n <= 100000 for k, n in v.items()):
            raise ValueError("fault_disagreements too large")
        return v


class ReportOut(BaseModel):
    summary: str
    concerns: list[str]
    suggestions: list[str]
    source: str


class AlertOut(ORM):
    id: int
    patient_id: int
    kind: str
    detail: str
    created_at: UTCDateTime
    resolved: bool


class RiskFactor(BaseModel):
    feature: str
    effect: float  # log-odds contribution; positive pushes risk up


class RiskOut(BaseModel):
    dropout_probability: float
    level: Literal["low", "medium", "high"]
    model: str
    horizon_days: int
    factors: list[RiskFactor]


class ShadowSummary(BaseModel):
    exercise_id: str
    model_version: str
    runs: int
    windows: int
    exercise_mismatch_rate: float
    fault_disagreement_per_window: float
    mean_latency_ms: float
    mean_visibility: float


class MonitoringOut(BaseModel):
    shadow: list[ShadowSummary]
    visibility_drift: float | None  # last-7-day minus prior mean visibility; strongly negative = camera conditions degraded
    chat_messages: int
    guardrail_hits: int
    mean_chat_latency_ms: float | None
