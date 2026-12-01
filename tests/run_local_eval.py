#!/usr/bin/env python3
"""Local eval: run the real pipeline over the synthetic sample set.

Scoring mirrors the brief: exact match after normalization = pass.
Character accuracy (1 - levenshtein/max_len, on normalized strings) is
reported alongside. Every miss is printed in full — fail loudly.

Usage:  python3 tests/run_local_eval.py
Writes: tests/results/local_eval.json
"""

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from agent.ocr_engine import RapidOCRBackend  # noqa: E402
from agent.pipeline import run_on_image  # noqa: E402
from agent.postprocess import normalize  # noqa: E402


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_accuracy(got: str, want: str) -> float:
    if not want:
        return 1.0 if not got else 0.0
    return max(0.0, 1.0 - levenshtein(got, want) / max(len(got), len(want)))


def main() -> int:
    expected = json.loads((HERE / "expected.json").read_text())
    engine = RapidOCRBackend()
    rows, passes = [], 0
    for name in sorted(expected):
        path = HERE / "samples" / name
        t0 = time.time()
        text, conf, detail = run_on_image(engine, str(path))
        dt = time.time() - t0
        got_n, want_n = normalize(text), normalize(expected[name])
        ok = got_n == want_n
        passes += ok
        rows.append({
            "file": name, "expected": expected[name], "got": text,
            "pass": ok, "char_acc": round(char_accuracy(got_n, want_n), 4),
            "confidence": round(conf, 4), "variant": detail["variant"],
            "secs": round(dt, 2),
            "raw_lines": [t for _, t, _ in detail["lines"]],
        })
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] {name}: expected={expected[name]!r} got={text!r} "
              f"char_acc={rows[-1]['char_acc']} variant={detail['variant']} {dt:.1f}s")
        if not ok:
            print(f"       raw lines: {rows[-1]['raw_lines']}")
    mean_acc = sum(r["char_acc"] for r in rows) / len(rows)
    print(f"\nEXACT {passes}/{len(rows)}   MEAN CHAR ACCURACY {mean_acc:.4f}")
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "local_eval.json").write_text(json.dumps(
        {"exact": f"{passes}/{len(rows)}", "mean_char_accuracy": round(mean_acc, 4),
         "rows": rows}, ensure_ascii=False, indent=2))
    return 0 if passes == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
