"""Fail (exit 1) when any tracked metric violates ml/eval/gates.yaml.  python -m ml.eval.gates"""

from __future__ import annotations

import json
import sys

import yaml

from ml.config import params, path


def dig(d: dict, dotted: str):
    for part in dotted.split("."):
        d = d[part]
    return d


def check(gates: dict) -> list[str]:
    failures = []
    for name, g in gates.items():
        f = path(g["file"])
        if not f.exists():
            if not g.get("optional"):
                failures.append(f"{name}: missing {g['file']}")
            continue
        data = json.loads(f.read_text())
        for key, bound in g.get("min", {}).items():
            try:
                v = dig(data, key)
            except KeyError:
                failures.append(f"{name}.{key}: metric missing")
                continue
            if not v >= bound:
                failures.append(f"{name}.{key} = {v:.4g} < min {bound}")
        for key, bound in g.get("max", {}).items():
            try:
                v = dig(data, key)
            except KeyError:
                failures.append(f"{name}.{key}: metric missing")
                continue
            if not v <= bound:
                failures.append(f"{name}.{key} = {v:.4g} > max {bound}")
    return failures


def main() -> None:
    failures = check(yaml.safe_load(path(params()["gates"]).read_text()))
    for f in failures:
        print("GATE FAIL:", f)
    print("all gates passed" if not failures else f"{len(failures)} gate(s) failed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
