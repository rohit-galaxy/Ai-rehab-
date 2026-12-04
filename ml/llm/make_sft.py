"""Build instruction-tuning data for the coach and report writer.

Report pairs are faithful by construction (targets come from the same facts). Coach pairs
are grounded in corpus passages. `--teacher` adds distilled answers from a larger Ollama
model for human review; nothing is trained on unreviewed teacher output unless you pass --accept-teacher.

    PYTHONPATH=backend python -m ml.llm.make_sft --n-reports 1500 --out ml/data/sft
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from app.ai import report as R  # backend module: single source of truth for prompt, schema and template
from app.ai.coach import SYSTEM
from app.ai.rag import CORPUS_DIR, chunk_markdown

EXERCISES = ["Straight Leg Raise", "Heel Slides", "Mini Squat", "Shoulder Flexion", "Shoulder Abduction", "Hip Abduction", "Glute Bridge", "Bird Dog"]
NAMES = ["Murugan", "Lakshmi", "Ravi", "Selvi", "Karthik", "Meena", "Arun", "Priya", "Suresh", "Anitha"]
QUESTION_FORMS = ["{t}?", "Can you explain: {t}", "{t} - what should I do?", "I have a question about {t}"]
TA_Q = {"en": "{}", "ta": "{}"}


def fake_facts(rng: random.Random) -> dict:
    eligible = rng.randint(7, 28)
    done = rng.randint(0, eligible)
    sessions = []
    for i in range(rng.randint(1, 3)):
        ex = rng.sample(EXERCISES, rng.randint(1, 3))
        sessions.append({"date": f"2026-11-{rng.randint(1, 28):02d}", "completed": rng.random() > 0.3,
                         "pain_before": rng.randint(0, 6), "pain_after": rng.randint(0, 8),
                         "exercises": [{"exercise": e, "reps_done": rng.randint(4, 12), "reps_correct": rng.randint(2, 10),
                                        "form_score": rng.randint(30, 100)} for e in ex]})
    return {"patient": rng.choice(NAMES), "window_days": 14, "adherence_pct": round(100 * done / eligible, 1), "completed_days": done,
            "eligible_days": eligible, "missed_in_a_row": rng.randint(0, 5), "current_streak": rng.randint(0, 10),
            "pain_rising": rng.random() < 0.25, "avg_form_score": round(rng.uniform(35, 95), 1), "recent_sessions": sessions}


def report_pair(rng: random.Random) -> dict:
    f = fake_facts(rng)
    t = R.template_report(f)
    target = json.dumps({"summary": t.summary, "concerns": t.concerns, "suggestions": t.suggestions}, ensure_ascii=False)
    assert not R.unfaithful_numbers(target, f)
    return {"messages": [{"role": "system", "content": R.PROMPT}, {"role": "user", "content": json.dumps(f)},
                         {"role": "assistant", "content": target}], "task": "report"}


def coach_pairs(rng: random.Random) -> list[dict]:
    out = []
    for path in sorted(CORPUS_DIR.glob("*.md")):
        for title, text in chunk_markdown(path.stem, path.read_text()):
            topic = title.split(": ", 1)[1].lower()
            q = rng.choice(QUESTION_FORMS).format(t=topic)
            ctx = f"Guidance ({title}): {text}"
            out.append({"messages": [{"role": "system", "content": SYSTEM["en"]},
                                     {"role": "user", "content": q},
                                     {"role": "tool", "name": "search_protocols", "content": str({"passages": [{"source": title, "text": text}]})},
                                     {"role": "assistant", "content": text}], "task": "coach", "context": ctx})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-reports", type=int, default=1500)
    ap.add_argument("--out", default="ml/data/sft")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = [report_pair(rng) for _ in range(a.n_reports)] + coach_pairs(rng) * 3
    rng.shuffle(rows)
    cut = int(len(rows) * 0.95)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", rows[:cut]), ("val", rows[cut:])):
        (out / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in part) + "\n")
    print(f"train={cut} val={len(rows) - cut} -> {out}")


if __name__ == "__main__":
    main()
