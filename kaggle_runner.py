"""Kaggle Notebook (.ipynb) Builder, Pusher, Monitor & Downloader for HOLON-JEPA 2.0.

Strictly adheres to user safety & account rules:
  - Exclusive account: `nguyentiendat25505` via `KAGGLE_API_TOKEN` env var (NEVER touches ~/.kaggle/kaggle.json).
  - Mandatory `kernel_type="notebook"` (.ipynb), `machine_shape="NvidiaTeslaT4"`,
    `enable_gpu=True`, `enable_internet=True`, `is_private=True`.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parent
BUNDLES_DIR = ROOT_DIR / "kaggle_bundles"
RESULTS_DIR = ROOT_DIR / "results"
KAGGLE_USER = "nguyentiendat25505"

DOCKER_IMAGE_PIN = "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"

JOBS_SPEC: Dict[str, Dict[str, object]] = {
    "k1_v2": {
        "slug": "holon-jepa-v2-k1-pixel-ciob-gamble",
        "id_no": 149142845,
        "title": "HOLON JEPA v2 K1 Pixel CIOB Gamble",
        "script": "exp_k1_v2.py",
        "extra_files": ["holon_core.py"],
        "args": ["--seeds", "42", "43", "44", "--output-dir", "/kaggle/working"],
    },
    "k3_v2": {
        "slug": "holon-jepa-v2-k3-wreath-kv-recall",
        "id_no": 149142861,
        "title": "HOLON JEPA v2 K3 Wreath KV Recall",
        "script": "exp_k3_v2.py",
        "extra_files": ["holon_core.py"],
        "args": ["--seeds", "42", "43", "44", "--output-dir", "/kaggle/working"],
    },
    "k2_v2": {
        "slug": "holon-jepa-v2-k2-platonic-morphism-align",
        "title": "HOLON JEPA v2 K2 Platonic Morphism Align",
        "script": "exp_k2_v2.py",
        "extra_files": ["holon_core.py"],
        "args": ["--seeds", "42", "43", "44", "--output-dir", "/kaggle/working"],
    },
    "k4_v2": {
        "slug": "holon-jepa-v2-k4-strips-adjoint-keydoor",
        "title": "HOLON JEPA v2 K4 STRIPS Adjoint KeyDoor",
        "script": "exp_k4_v2.py",
        "extra_files": ["holon_core.py"],
        "args": ["--seeds", "42", "43", "44", "--output-dir", "/kaggle/working"],
    },
    "k5_v2": {
        "slug": "holon-jepa-v2-k5-arc-agi-3-abduction-evci",
        "title": "HOLON JEPA v2 K5 ARC AGI 3 Abduction EVCI",
        "script": "exp_k5_v2.py",
        "extra_files": ["holon_core.py"],
        "args": ["--seeds", "42", "43", "44", "--output-dir", "/kaggle/working"],
    },
    "phase2_suite": {
        "slug": "holon-jepa-v2-k1-pixel-ciob-gamble",
        "id_no": 149142845,
        "title": "HOLON JEPA v2 K1 Pixel CIOB Gamble",
        "script": "run_phase2_suite.py",
        "extra_files": ["holon_core.py", "exp_k2_v2.py", "exp_k4_v2.py", "exp_k5_v2.py"],
        "args": ["--seeds", "42", "43", "44", "--output-dir", "/kaggle/working"],
    },
    "phase2_suite_s2": {
        "slug": "holon-jepa-v2-k3-wreath-kv-recall",
        "id_no": 149142861,
        "title": "HOLON JEPA v2 K3 Wreath KV Recall",
        "script": "run_phase2_suite.py",
        "extra_files": ["holon_core.py", "exp_k2_v2.py", "exp_k4_v2.py", "exp_k5_v2.py"],
        "args": ["--seeds", "42", "43", "44", "--output-dir", "/kaggle/working"],
    },
    "k4_k5_v1": {
        "slug": "holon-jepa-v2-k3-wreath-kv-recall",
        "id_no": 149142861,
        "title": "HOLON JEPA v2 K3 Wreath KV Recall",
        "script": "run_k4_k5_suite.py",
        "extra_files": ["holon_core.py", "exp_k4_v2.py", "exp_k5_v2.py"],
        "args": ["--seeds", "42", "43", "44", "--output-dir", "/kaggle/working"],
    },
    "k4_v2_s2": {
        "slug": "holon-jepa-v2-k3-wreath-kv-recall",
        "id_no": 149142861,
        "title": "HOLON JEPA v2 K3 Wreath KV Recall",
        "script": "exp_k4_v2.py",
        "extra_files": ["holon_core.py"],
        "args": ["--seeds", "42", "43", "44", "--output-dir", "/kaggle/working"],
    },
    "k4_k3_final": {
        "slug": "holon-jepa-v2-k4-k3-final",
        "title": "HOLON JEPA v2 K4 K3 Final",
        "script": "run_k4_k3_final.py",
        "extra_files": ["holon_core.py", "exp_k4_v2.py", "exp_k3_v2.py"],
        "args": ["--seeds", "42", "43", "44", "--output-dir", "/kaggle/working"],
    },
    "k4_v2_final": {
        "slug": "holon-jepa-v2-k4-zero-quant",
        "title": "HOLON JEPA v2 K4 Zero Quant",
        "script": "exp_k4_v2.py",
        "extra_files": ["holon_core.py"],
        "args": ["--seeds", "42", "43", "44", "--output-dir", "/kaggle/working"],
    },
}


def pack_file(path: Path) -> str:
    raw = path.read_bytes()
    return base64.b64encode(gzip.compress(raw, compresslevel=9)).decode("ascii")


def build_notebook_bundle(job_key: str) -> Path:
    spec = JOBS_SPEC[job_key]
    slug = str(spec["slug"])
    title = str(spec["title"])
    main_script = str(spec["script"])
    extra_files = list(spec["extra_files"])  # type: ignore[arg-type]
    cli_args = list(spec["args"])  # type: ignore[arg-type]

    out_dir = BUNDLES_DIR / job_key
    out_dir.mkdir(parents=True, exist_ok=True)

    payloads: Dict[str, str] = {}
    for fname in extra_files + [main_script]:
        fpath = ROOT_DIR / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing source file: {fpath}")
        payloads[fname] = pack_file(fpath)

    cell_lines = [
        "import base64, gzip, json, os, subprocess, sys, time\n",
        "from pathlib import Path\n",
        "\n",
        "t0 = time.time()\n",
        "work = Path('/kaggle/working')\n",
        "work.mkdir(parents=True, exist_ok=True)\n",
        "os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'\n",
        "\n",
        "import torch\n",
        "print(f'[GPU CHECK] torch={torch.__version__} cuda={torch.cuda.is_available()} count={torch.cuda.device_count()}', flush=True)\n",
        "if torch.cuda.is_available():\n",
        "    for i in range(torch.cuda.device_count()):\n",
        "        print(f'  GPU {i}: {torch.cuda.get_device_name(i)}', flush=True)\n",
        "\n",
        f"PAYLOADS = {json.dumps(payloads, indent=2)}\n",
        "for fname, b64 in PAYLOADS.items():\n",
        "    raw = gzip.decompress(base64.b64decode(b64.encode('ascii')))\n",
        "    (work / fname).write_bytes(raw)\n",
        "    print(f'[UNPACK] {fname} ({len(raw):,} bytes)', flush=True)\n",
        "\n",
        f"cmd = [sys.executable, '-u', str(work / {json.dumps(main_script)})] + {json.dumps(cli_args)}\n",
        "print('[RUN]', ' '.join(cmd), flush=True)\n",
        "env = os.environ.copy()\n",
        "env['PYTHONPATH'] = str(work) + os.pathsep + env.get('PYTHONPATH', '')\n",
        "proc = subprocess.Popen(cmd, cwd=str(work), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n",
        "assert proc.stdout is not None\n",
        "for line in proc.stdout:\n",
        "    print(line, end='', flush=True)\n",
        "rc = proc.wait()\n",
        "if rc != 0:\n",
        "    raise RuntimeError(f'Experiment exited with non-zero code {rc}')\n",
        "print(f'\\n[COMPLETE] Finished cleanly in {(time.time() - t0)/60.0:.2f} minutes.', flush=True)\n",
    ]

    notebook_json = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [f"# {title}\n", "Automated HOLON-JEPA 2.0 GPU Falsification Run.\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": cell_lines,
            },
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    nb_filename = f"{slug}.ipynb"
    (out_dir / nb_filename).write_text(json.dumps(notebook_json, indent=2), encoding="utf-8")

    kernel_meta: Dict[str, object] = {
        "id": f"{KAGGLE_USER}/{slug}",
        "title": title,
        "code_file": nb_filename,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "keywords": ["gpu"],
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
        "docker_image": DOCKER_IMAGE_PIN,
        "machine_shape": "NvidiaTeslaT4",
    }
    if "id_no" in spec:
        kernel_meta["id_no"] = int(spec["id_no"])  # type: ignore[arg-type]
    (out_dir / "kernel-metadata.json").write_text(json.dumps(kernel_meta, indent=2), encoding="utf-8")
    print(f"[BUILT] {job_key} -> {out_dir / nb_filename} (id={kernel_meta['id']})")
    return out_dir


def get_kaggle_env() -> Dict[str, str]:
    token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if not token:
        raise RuntimeError("KAGGLE_API_TOKEN env var is required (never touch ~/.kaggle/kaggle.json)!")
    env = os.environ.copy()
    env["KAGGLE_API_TOKEN"] = token
    env["KAGGLE_USERNAME"] = KAGGLE_USER
    return env


def push_job(job_key: str) -> None:
    bundle_dir = build_notebook_bundle(job_key)
    env = get_kaggle_env()
    p = subprocess.run(
        ["kaggle", "kernels", "push", "-p", str(bundle_dir)],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    print(f"[PUSH {job_key}] rc={p.returncode}")
    if p.stdout.strip():
        print(" ", p.stdout.strip())
    if p.stderr.strip():
        print("  STDERR:", p.stderr.strip())
    if p.returncode != 0 or "Kernel push error" in (p.stdout + p.stderr):
        raise RuntimeError(f"Failed to push {job_key}: {(p.stdout + p.stderr).strip()}")


def check_status(job_keys: List[str]) -> Dict[str, str]:
    from concurrent.futures import ThreadPoolExecutor

    env = get_kaggle_env()
    statuses: Dict[str, str] = {}
    ts_str = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"=== KAGGLE STATUS CHECK @ {ts_str} ({KAGGLE_USER}) ===")

    def _one(jk: str):
        slug = str(JOBS_SPEC[jk]["slug"])
        ref = f"{KAGGLE_USER}/{slug}"
        p = subprocess.run(
            ["kaggle", "kernels", "status", ref],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        out = (p.stdout + " " + p.stderr).strip()
        st = "UNKNOWN"
        for cand in ("RUNNING", "QUEUED", "COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED"):
            if f"KernelWorkerStatus.{cand}" in out or f'"{cand}"' in out or f"status {cand}" in out.upper():
                st = cand
                break
        return jk, ref, st, out

    with ThreadPoolExecutor(max_workers=len(job_keys)) as ex:
        for jk, ref, st, out in ex.map(_one, job_keys):
            statuses[jk] = st
            print(f"  {jk:8s} | {ref:42s} | {st:10s} | raw={out}")
    return statuses


def download_job(job_key: str) -> Path:
    env = get_kaggle_env()
    slug = str(JOBS_SPEC[job_key]["slug"])
    ref = f"{KAGGLE_USER}/{slug}"
    dst = RESULTS_DIR / job_key
    dst.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(
        ["kaggle", "kernels", "output", ref, "-p", str(dst)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    print(f"[DOWNLOAD {job_key}] rc={p.returncode} -> {dst}")
    if p.stdout.strip():
        print(" ", p.stdout.strip())
    if p.stderr.strip():
        print("  STDERR:", p.stderr.strip())
    for f in sorted(dst.iterdir()):
        print(f"  + {f.name} ({f.stat().st_size:,} bytes)")
    return dst


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["build", "push", "status", "download"])
    parser.add_argument("jobs", nargs="+", choices=list(JOBS_SPEC.keys()))
    args = parser.parse_args()

    if args.action == "build":
        for j in args.jobs:
            build_notebook_bundle(j)
    elif args.action == "push":
        for j in args.jobs:
            push_job(j)
    elif args.action == "status":
        check_status(args.jobs)
    elif args.action == "download":
        for j in args.jobs:
            download_job(j)


if __name__ == "__main__":
    main()
