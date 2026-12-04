"""Final Combined GPU Verification Runner for HOLON-JEPA 2.0: K4-v2 (v2) + K3-v2 (v6)."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--output-dir", type=str, default="/kaggle/working")
    parser.add_argument("--sanity", action="store_true")
    args = parser.parse_args()

    work = Path(__file__).resolve().parent
    t_all = time.time()
    scripts = [
        ("K4-v2 (v2 non-static STRIPS)", "exp_k4_v2.py"),
        ("K3-v2 (v6 algebraic closure)", "exp_k3_v2.py"),
    ]
    failed = []
    for label, script in scripts:
        t0 = time.time()
        cmd = [sys.executable, "-u", str(work / script), "--output-dir", args.output_dir]
        if args.sanity:
            cmd.append("--sanity")
        else:
            cmd.extend(["--seeds"] + [str(s) for s in args.seeds])
        print(f"\n==================== [FINAL SUITE] STARTING {label} ====================", flush=True)
        rc = subprocess.call(cmd, cwd=str(work))
        dt = (time.time() - t0) / 60.0
        print(f"==================== [FINAL SUITE] {label} DONE (rc={rc}, {dt:.2f} min) ====================", flush=True)
        if rc != 0:
            failed.append((label, rc))

    print(f"\n[FINAL SUITE FINISHED] total={(time.time() - t_all)/60.0:.2f} min | failed={failed}", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
