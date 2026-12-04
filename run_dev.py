#!/usr/bin/env python3
"""Local dev test runner and official-logic scorer for ./examples."""

import bisect
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

VALID_LABELS = {
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
}
CHANGE_LABELS = {"sustained_rise", "step_stable", "spike_recovery"}
TIME_CAP_SEC = 1.2
ONSET_TOL_DAYS = 4.0


def bracket_interval(timestamps: list[float], ref_onset: float) -> tuple[float, float]:
    """Return closed interval [lo, hi] of raw readings bracketing ref_onset."""
    pos = bisect.bisect_left(timestamps, ref_onset)
    if pos < len(timestamps) and timestamps[pos] == ref_onset:
        return (ref_onset, ref_onset)
    if pos == 0:
        return (timestamps[0], timestamps[0])
    if pos >= len(timestamps):
        return (timestamps[-1], timestamps[-1])
    return (timestamps[pos - 1], timestamps[pos])


def score_case(in_path: Path, ref_path: Path, out_path: Path) -> tuple[bool, str]:
    with in_path.open("r", encoding="utf-8") as f:
        inp = json.loads(f.read())
    with ref_path.open("r", encoding="utf-8") as f:
        ref = json.loads(f.read())

    if not out_path.exists():
        return False, "missing output file"

    raw_text = out_path.read_text(encoding="utf-8")
    lines = [ln for ln in raw_text.splitlines() if ln.strip() != ""]
    if len(lines) != 1:
        return False, f"expected 1 JSON line, got {len(lines)}"

    try:
        pred = json.loads(lines[0])
    except json.JSONDecodeError as exc:
        return False, f"invalid JSON: {exc}"

    if not isinstance(pred, dict) or set(pred.keys()) != {"label", "onset_time"}:
        return False, f"bad keys: {pred!r}"

    label = pred["label"]
    onset = pred["onset_time"]
    if label not in VALID_LABELS:
        return False, f"invalid label: {label!r}"

    ts = inp["timestamps"]
    t_min, t_max = ts[0], ts[-1]

    if label in CHANGE_LABELS:
        if (
            isinstance(onset, bool)
            or not isinstance(onset, (int, float))
            or not math.isfinite(onset)
        ):
            return False, f"change label requires finite onset_time, got {onset!r}"
        if not (t_min <= onset <= t_max):
            return False, f"onset_time {onset} outside [{t_min}, {t_max}]"
    else:
        if onset is not None:
            return False, f"non-change label requires null onset_time, got {onset!r}"

    ref_label = ref["label"]
    ref_onset = ref["onset_time"]
    if label != ref_label:
        return False, f"label mismatch: pred={label} (onset={onset}) vs ref={ref_label} (onset={ref_onset})"

    if ref_label in CHANGE_LABELS:
        lo, hi = bracket_interval(ts, ref_onset)
        if not (lo - ONSET_TOL_DAYS <= onset <= hi + ONSET_TOL_DAYS):
            return (
                False,
                f"onset out of tolerance: pred={onset:.4f}, ref={ref_onset:.4f}, "
                f"allowed=[{lo - ONSET_TOL_DAYS:.4f}, {hi + ONSET_TOL_DAYS:.4f}]",
            )
        dist = 0.0 if lo <= onset <= hi else min(abs(onset - lo), abs(onset - hi))
        return True, f"label={label}, onset={onset:.4f} (ref={ref_onset:.4f}, bracket_dist={dist:.4f}d)"

    return True, f"label={label}, onset=null"


def main() -> int:
    repo_root = Path(__file__).resolve().parent
    examples_dir = repo_root / "examples"
    main_py = repo_root / "main.py"

    in_files = sorted(examples_dir.glob("*.in"))
    if not in_files:
        print("No *.in files found in ./examples", file=sys.stderr)
        return 1

    passed = 0
    total = len(in_files)

    # Run per-case in isolated temp dirs to also verify per-case timing under 1.2s,
    # plus a batch run over all files together.
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        batch_in = tmp_path / "batch_in"
        batch_out = tmp_path / "batch_out"
        batch_in.mkdir()
        batch_out.mkdir()

        for in_file in in_files:
            stem = in_file.stem
            ref_file = examples_dir / f"{stem}.out"
            case_in = tmp_path / f"in_{stem}"
            case_out = tmp_path / f"out_{stem}"
            case_in.mkdir()
            case_out.mkdir()
            shutil.copy2(in_file, case_in / in_file.name)
            shutil.copy2(in_file, batch_in / in_file.name)

            env = os.environ.copy()
            env["MAKEFUN_INPUT_DIR"] = str(case_in)
            env["MAKEFUN_OUTPUT_DIR"] = str(case_out)
            env["PYTHONDONTWRITEBYTECODE"] = "1"

            t0 = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, str(main_py)],
                env=env,
                capture_output=True,
                text=True,
            )
            elapsed = time.perf_counter() - t0

            if proc.returncode != 0:
                print(f"[FAIL] {stem}: main.py exited {proc.returncode}: {proc.stderr.strip()}")
                continue

            ok, detail = score_case(in_file, ref_file, case_out / f"{stem}.out")
            time_ok = elapsed <= TIME_CAP_SEC
            status = "PASS" if (ok and time_ok) else "FAIL"
            if ok and time_ok:
                passed += 1
            time_note = f"{elapsed*1000:.1f}ms" + ("" if time_ok else " [TLE]")
            print(f"[{status}] {stem:6s} ({time_note:>8s}): {detail}")

        # Verify batch execution mode as well
        env = os.environ.copy()
        env["MAKEFUN_INPUT_DIR"] = str(batch_in)
        env["MAKEFUN_OUTPUT_DIR"] = str(batch_out)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, str(main_py)], env=env, capture_output=True, text=True)
        batch_elapsed = time.perf_counter() - t0
        batch_count = len(list(batch_out.glob("*.out")))
        print(f"\nBatch run: {batch_count}/{total} files written in {batch_elapsed*1000:.1f}ms (exit={proc.returncode})")

    print(f"Summary: {passed}/{total} passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
