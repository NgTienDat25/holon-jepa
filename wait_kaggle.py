"""Zero-LLM-Token Background Kaggle Kernel Watcher (`wait_kaggle.py`).

Replaces `schedule` polling completely:
  - Runs in the background via `run_command(..., WaitMsBeforeAsync=500)`.
  - Loops internally in Python using `time.sleep(90)` (zero LLM wakeups while waiting).
  - Exits and wakes the LLM **EXACTLY ONCE** when a watched kernel hits:
      1) `COMPLETE`
      2) `ERROR` / `CANCEL_ACKNOWLEDGED` / `CANCEL_REQUESTED`
      3) `QUEUED` for > `max_queued_minutes` (default: 20 minutes)

Strictly enforces `nguyentiendat25505` via `KAGGLE_API_TOKEN` env var (never touches ~/.kaggle/kaggle.json).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

from kaggle_runner import JOBS_SPEC, KAGGLE_USER, RESULTS_DIR, download_job, get_kaggle_env

TERMINAL_OK = {"COMPLETE"}
TERMINAL_ERR = {"ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED"}


def resolve_target(target: str) -> Tuple[str, str]:
    """Return (label, full_kernel_ref) from either a JOBS_SPEC key or 'user/slug'."""
    if target in JOBS_SPEC:
        slug = str(JOBS_SPEC[target]["slug"])
        return target, f"{KAGGLE_USER}/{slug}"
    if "/" in target:
        user, slug = target.split("/", 1)
        if user != KAGGLE_USER:
            raise ValueError(f"Forbidden Kaggle account '{user}'; only '{KAGGLE_USER}' is allowed!")
        return slug, target
    return target, f"{KAGGLE_USER}/{target}"


def fetch_single_status(label: str, ref: str, env: Dict[str, str]) -> Tuple[str, str, str, str]:
    try:
        p = subprocess.run(
            ["kaggle", "kernels", "status", ref],
            env=env,
            capture_output=True,
            text=True,
            timeout=45,
        )
        raw = (p.stdout + " " + p.stderr).strip()
    except Exception as exc:
        return label, ref, "UNKNOWN", f"exception: {exc}"

    status = "UNKNOWN"
    for cand in ("RUNNING", "QUEUED", "COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED"):
        if f"KernelWorkerStatus.{cand}" in raw or f'"{cand}"' in raw or f"STATUS {cand}" in raw.upper():
            status = cand
            break
    return label, ref, status, raw


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sleep inside Python (time.sleep(90)) and exit ONCE on COMPLETE / ERROR / QUEUED > 20 min."
    )
    parser.add_argument(
        "targets",
        nargs="+",
        help="Job keys from kaggle_runner.py (e.g. k1_v2 k3_v2) or kernel slugs/refs.",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=int,
        default=90,
        help="Internal Python polling interval in seconds (default: 90).",
    )
    parser.add_argument(
        "--max-queued-minutes",
        type=float,
        default=20.0,
        help="Exit with QUEUED_TIMEOUT if a kernel stays QUEUED longer than this many minutes (default: 20.0).",
    )
    parser.add_argument(
        "--wait-all",
        action="store_true",
        help="If set, wait until ALL targets finish (still exits immediately on ERROR or QUEUED > max_queued_minutes).",
    )
    parser.add_argument(
        "--download-on-complete",
        action="store_true",
        help="Automatically download outputs via kaggle_runner.download_job when a JOBS_SPEC target completes.",
    )
    args = parser.parse_args()

    env = get_kaggle_env()
    resolved: List[Tuple[str, str]] = [resolve_target(t) for t in args.targets]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS_DIR / "wait_kaggle.log"

    t_start = time.time()
    queued_since: Dict[str, float] = {}
    downloaded: set[str] = set()
    poll_idx = 0

    def log_line(msg: str) -> None:
        print(msg, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    log_line(
        f"[WAIT_KAGGLE START] targets={[r[1] for r in resolved]} "
        f"sleep={args.sleep_seconds}s max_queued={args.max_queued_minutes}m wait_all={args.wait_all}"
    )

    while True:
        poll_idx += 1
        now = time.time()
        ts = time.strftime("%Y-%m-%d %H:%M:%S")

        with ThreadPoolExecutor(max_workers=len(resolved)) as ex:
            results = list(ex.map(lambda item: fetch_single_status(item[0], item[1], env), resolved))

        summary_parts: List[str] = []
        completed_labels: List[str] = []
        error_labels: List[Tuple[str, str, str]] = []
        queued_timeout_labels: List[Tuple[str, str, float]] = []

        for label, ref, st, raw in results:
            if st == "QUEUED":
                if label not in queued_since:
                    queued_since[label] = now
                q_mins = (now - queued_since[label]) / 60.0
                summary_parts.append(f"{label}={st}({q_mins:.1f}m)")
                if q_mins > args.max_queued_minutes:
                    queued_timeout_labels.append((label, ref, q_mins))
            else:
                queued_since.pop(label, None)
                summary_parts.append(f"{label}={st}")

            if st in TERMINAL_OK:
                completed_labels.append(label)
                if args.download_on_complete and label in JOBS_SPEC and label not in downloaded:
                    download_job(label)
                    downloaded.add(label)
            elif st in TERMINAL_ERR:
                error_labels.append((label, ref, raw))

        elapsed_m = (now - t_start) / 60.0
        log_line(f"[POLL #{poll_idx:03d} @ {ts} | +{elapsed_m:.1f}m] " + " | ".join(summary_parts))

        # 1. Immediate wake on ERROR / CANCELLED
        if error_labels:
            log_line(f"[WAKEUP: ERROR] Kernel error/cancel detected: {error_labels}")
            sys.exit(1)

        # 2. Immediate wake on QUEUED > max_queued_minutes
        if queued_timeout_labels:
            log_line(
                f"[WAKEUP: QUEUED_TIMEOUT] Kernel(s) exceeded {args.max_queued_minutes:.1f}m in QUEUED: "
                f"{queued_timeout_labels}"
            )
            sys.exit(2)

        # 3. Wake on COMPLETE (either ANY complete by default, or ALL complete when --wait-all is set)
        if args.wait_all:
            if len(completed_labels) == len(resolved):
                log_line(f"[WAKEUP: ALL_COMPLETE] All watched kernels finished cleanly: {completed_labels}")
                sys.exit(0)
        else:
            if completed_labels:
                log_line(f"[WAKEUP: COMPLETE] Completed kernel(s): {completed_labels}")
                sys.exit(0)

        time.sleep(args.sleep_seconds)


if __name__ == "__main__":
    main()
