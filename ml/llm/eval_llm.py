"""Report faithfulness and schema validity of a served model on held-out facts.

    PYTHONPATH=backend python -m ml.llm.eval_llm --model rehab-coach --n 50
Writes ml/artifacts/metrics/llm.json. Needs a running Ollama server.
"""

from __future__ import annotations

import argparse
import json
import random

from app.ai import report as R
from app.ai.llm_client import LLMUnavailable, OllamaClient
from ml.llm.make_sft import fake_facts
from ml.tracking import write_metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:3b-instruct")
    ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args()
    rng = random.Random(12345)  # held-out seed, never used by make_sft
    llm = OllamaClient(model=a.model)
    valid = faithful = 0
    latencies = []
    import time

    for _ in range(a.n):
        f = fake_facts(rng)
        t0 = time.perf_counter()
        try:
            raw = llm.chat([{"role": "system", "content": R.PROMPT}, {"role": "user", "content": json.dumps(f)}], schema=R.SCHEMA)
            d = json.loads(raw.content)
            text = " ".join([d["summary"], *d["concerns"], *d["suggestions"]])
        except (LLMUnavailable, ValueError, KeyError):
            continue
        latencies.append(time.perf_counter() - t0)
        valid += 1
        faithful += not R.unfaithful_numbers(text, f)
    m = {"n": a.n, "schema_valid_rate": valid / a.n, "faithful_rate": faithful / a.n,
         "mean_latency_s": sum(latencies) / max(1, len(latencies)), "model": a.model}
    write_metrics("llm", m)
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
