"""Experiment K2-v2: Automorphism-Quotient Cross-Modal Platonic Morphism Alignment at d = 256.

Trains two completely independent neural world models (Modality A: 64x64 Vision Patch-CNN;
Modality B: Symbolic/Sensor MLP) with SIGReg + Isotropy + Anti-Casimir Kinetic Anchor +
Surjective O(8)^32 Holonomic Operators on UNPAIRED trajectories (0 paired samples during
representation & operator learning!).

Evaluates zero-shot cross-modal alignment & Top-1/Top-5 retrieval (pool = 500 unseen states)
at d = 256 (H = 32 blocks of O(8) -> 32! * 2^32 ~ 1.1e45 discrete symmetries + O(256) continuous!):
  - World A (Asymmetric Action Algebra, Aut(A) = {e})
  - World B (Symmetric S_3 3-Generator Automorphism Algebra, |Aut(A)| = 6)

Compares across N_pairs in {0, 1, 3, 10, 64, 256}:
  1. Orthogonal Procrustes (standard point-cloud alignment)
  2. Ridge Linear Map (Platonic Reasoning arXiv:2611.41696 10-pair style alignment)
  3. HOLON-v1 Naive Zero-Pair (ignores Aut(A) & 2^32 block-sign Schur obstruction)
  4. HOLON-JEPA 2.0 Automorphism-Quotient Morphism Alignment

Decisive GO Criterion (from holon_jepa_v2_cosmic_paradigm.md):
  - > 85% zero-shot cross-modal retrieval accuracy at N_pairs = 1..3 on d = 256
    (matching 64-256 pair Procrustes/Ridge baselines at 20x-100x lower pair budget!).
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import scipy.linalg
import torch
import torch.nn as nn
import torch.nn.functional as F

from holon_core import (
    HolonomicOperatorBook,
    SIGRegLoss,
    align_platonic_morphisms,
    apply_block_orthogonal,
)


class PlatonicDualModalityWorld:
    """Underlying 256-dim (H=32, m=8) physical state observed via Vision (64x64x3) & Symbolic Sensor."""

    def __init__(self, device: torch.device, H: int = 32, m: int = 8, symmetric: bool = False, seed: int = 42) -> None:
        self.device = device
        self.H = H
        self.m = m
        self.d = H * m
        self.symmetric = symmetric
        self.n_ops = 6
        rng = np.random.default_rng(seed)

        ops = np.zeros((self.n_ops, H, m, m), dtype=np.float32)
        if not symmetric:
            # Distinct rotation speeds/structures per operator & per block -> Aut(A) = {e}, unique block spectra!
            for op in range(self.n_ops):
                for h in range(H):
                    scale = 0.30 + 0.16 * op + 0.045 * h
                    A = rng.normal(size=(m, m)) * scale
                    ops[op, h] = scipy.linalg.expm(0.5 * (A - A.T)).astype(np.float32)
        else:
            # Exact S_3 Algebra Automorphism on ops (0, 1, 2) via coordinate S_3 representation on (0, 1, 2),
            # while ops (3, 4, 5) commute with S_3 and distinguish all H blocks cleanly!
            P_cyc = np.eye(m, dtype=np.float64)
            P_cyc[:3, :3] = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.float64)
            u1 = np.array([1.0, 1.0, 1.0], dtype=np.float64) / math.sqrt(3.0)
            u2 = np.array([1.0, -1.0, 0.0], dtype=np.float64) / math.sqrt(2.0)
            u3 = np.array([1.0, 1.0, -2.0], dtype=np.float64) / math.sqrt(6.0)
            Q_s3 = np.eye(m, dtype=np.float64)
            Q_s3[:3, 0], Q_s3[:3, 1], Q_s3[:3, 2] = u1, u2, u3

            for h in range(H):
                A0 = np.zeros((m, m), dtype=np.float64)
                v_h = rng.normal(size=(m - 3,)) * (0.38 + 0.045 * h)
                A0[0, 3:] = v_h
                A0[3:, 0] = -v_h
                A0[1, 2] = 0.30 + 0.03 * h
                A0[2, 1] = -(0.30 + 0.03 * h)
                R0 = scipy.linalg.expm(A0)
                ops[0, h] = R0.astype(np.float32)
                ops[1, h] = (P_cyc @ R0 @ P_cyc.T).astype(np.float32)
                ops[2, h] = (P_cyc.T @ R0 @ P_cyc).astype(np.float32)
                for op in range(3, self.n_ops):
                    B_sub = rng.normal(size=(m - 2, m - 2)) * (0.30 + 0.16 * op + 0.045 * h)
                    R_sub = scipy.linalg.expm(0.5 * (B_sub - B_sub.T))
                    R_emb = np.eye(m, dtype=np.float64)
                    idx_inv = [0] + list(range(3, m))
                    R_emb[np.ix_(idx_inv, idx_inv)] = R_sub
                    ops[op, h] = (Q_s3 @ R_emb @ Q_s3.T).astype(np.float32)

        self.true_ops = torch.tensor(ops, device=device)

        # Well-conditioned orthonormal spatial patch basis in 16x16x3 -> upsampled to 64x64x3 RGB (exact kappa = 1.0!)
        G_patch = rng.normal(size=(3 * 16 * 16, self.d)).astype(np.float32)
        Q_patch, _ = np.linalg.qr(G_patch, mode="reduced")  # (768, d), exact orthonormal columns!
        patch_16 = torch.tensor((Q_patch.T * math.sqrt(768.0 / self.d)).reshape(self.d, 3, 16, 16), device=device)
        self.vis_basis = F.interpolate(patch_16, size=(64, 64), mode="bilinear", align_corners=False)

        # Scrambled unknown orthogonal gauge Q_secret + nonlinear symbolic sensor mixing!
        perm_b = rng.permutation(H)
        Q_sec = np.zeros((self.d, self.d), dtype=np.float32)
        for h_new in range(H):
            Q_h, _ = np.linalg.qr(rng.normal(size=(m, m)))
            Q_sec[h_new * m : (h_new + 1) * m, perm_b[h_new] * m : (perm_b[h_new] + 1) * m] = Q_h.astype(np.float32)
        self.Q_secret = torch.tensor(Q_sec, device=device)
        W_mix, _ = np.linalg.qr(rng.normal(size=(512, 512)))
        self.sym_proj = torch.tensor(W_mix[:, : self.d].astype(np.float32), device=device)

    @torch.no_grad()
    def observe_vision(self, s: torch.Tensor) -> torch.Tensor:
        out = []
        for i in range(0, len(s), 256):
            sb = s[i : i + 256]
            img = torch.einsum("bd,dchw->bchw", sb, self.vis_basis)
            img = img + 0.10 * torch.tanh(img) + 0.01 * torch.randn_like(img)
            out.append(img)
        return torch.cat(out, dim=0)

    @torch.no_grad()
    def observe_symbolic(self, s: torch.Tensor) -> torch.Tensor:
        h = (s @ self.Q_secret.t()) @ self.sym_proj.t()
        return h + 0.12 * torch.tanh(h) + 0.01 * torch.randn_like(h)

    @torch.no_grad()
    def sample_unpaired_transitions(self, n: int, modality: str, seed: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        torch.manual_seed(seed)
        s_t = torch.randn(n, self.d, device=self.device)
        acts = torch.randint(0, self.n_ops, (n,), device=self.device)
        R_sel = self.true_ops[acts]
        s_next = apply_block_orthogonal(R_sel, s_t)
        if modality == "vision":
            return self.observe_vision(s_t), self.observe_vision(s_next), acts
        return self.observe_symbolic(s_t), self.observe_symbolic(s_next), acts


class VisionEncoder256(nn.Module):
    """Residual Patch + ConvNet 64x64x3 Encoder preventing Casimir invariant collapse."""

    def __init__(self, d: int = 256) -> None:
        super().__init__()
        self.pool16 = nn.AvgPool2d(4)  # 64x64 -> 16x16x3 = 768
        self.lin = nn.Linear(3 * 16 * 16, d)
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 512),
            nn.SiLU(),
            nn.Linear(512, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(self.pool16(x).flatten(1)) + 0.25 * self.cnn(x)


class SymbolicEncoder256(nn.Module):
    def __init__(self, in_dim: int = 512, d: int = 256) -> None:
        super().__init__()
        self.lin = nn.Linear(in_dim, d)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.SiLU(),
            nn.Linear(512, 512),
            nn.SiLU(),
            nn.Linear(512, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x) + 0.25 * self.mlp(x)


def train_modality_jepa(
    enc: nn.Module,
    x_t: torch.Tensor,
    x_next: torch.Tensor,
    acts: torch.Tensor,
    H: int,
    m: int,
    n_ops: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> HolonomicOperatorBook:
    d = H * m
    op_book = HolonomicOperatorBook(
        num_ops=n_ops, num_blocks=H, block_dim=m, enable_reflection=False, enable_reset=False
    ).to(device)
    with torch.no_grad():
        op_book.raw_mat.normal_(0.0, 0.42)
    sigreg = SIGRegLoss(num_slices=128, num_knots=25).to(device)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(op_book.parameters()), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    n = len(x_t)
    eye_d = torch.eye(d, device=device)
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            zt = enc(x_t[idx])
            zn = enc(x_next[idx])
            R_batch = op_book.get_R(hard_reflection=True)[acts[idx]]
            z_pred = apply_block_orthogonal(R_batch, zt)
            zt_c = zt - zt.mean(dim=0, keepdim=True)
            cov_loss = F.mse_loss((zt_c.t() @ zt_c) / len(zt), eye_d)
            kin_hinge = F.relu(0.55 - (zn - zt).pow(2).mean(dim=-1).sqrt()).mean()
            loss = F.mse_loss(z_pred, zn) + 5.0 * cov_loss + 1.0 * sigreg(zt) + 1.5 * kin_hinge
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(op_book.parameters()), 5.0)
            opt.step()
        sched.step()
    return op_book


def eval_alignment(zA_test: np.ndarray, zB_test: np.ndarray, W_map: np.ndarray) -> Tuple[float, float, float]:
    pred_B = zA_test @ W_map.T
    ss_res = float(np.sum((zB_test - pred_B) ** 2))
    ss_tot = float(np.sum((zB_test - np.mean(zB_test, axis=0, keepdims=True)) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot

    p_norm = pred_B / (np.linalg.norm(pred_B, axis=-1, keepdims=True) + 1e-9)
    b_norm = zB_test / (np.linalg.norm(zB_test, axis=-1, keepdims=True) + 1e-9)
    sim = p_norm @ b_norm.T
    ranks = np.argsort(-sim, axis=-1)
    gt = np.arange(len(zA_test))[:, None]
    top1 = float(np.mean(ranks[:, :1] == gt))
    top5 = float(np.mean(np.any(ranks[:, :5] == gt, axis=-1)))
    return r2, top1, top5


def run_seed(seed: int, device: torch.device, sanity: bool = False) -> Dict[str, Dict[str, float]]:
    H, m = (8, 8) if sanity else (32, 8)  # Full GPU run: d = 256 (32 blocks of O(8))!
    d = H * m
    n_train = 256 if sanity else 12000
    n_pool = 100 if sanity else 500
    epochs = 2 if sanity else 55
    batch_size = 64 if sanity else 256

    out_metrics: Dict[str, Dict[str, float]] = {}

    for world_tag, is_sym in [("Asymmetric", False), ("Symmetric_S3", True)]:
        world = PlatonicDualModalityWorld(device=device, H=H, m=m, symmetric=is_sym, seed=seed)
        xA_t, xA_n, aA = world.sample_unpaired_transitions(n_train, "vision", seed=seed + 11)
        xB_t, xB_n, aB = world.sample_unpaired_transitions(n_train, "symbolic", seed=seed + 77)

        enc_A = VisionEncoder256(d=d).to(device)
        enc_B = SymbolicEncoder256(in_dim=512, d=d).to(device)

        op_A = train_modality_jepa(enc_A, xA_t, xA_n, aA, H, m, world.n_ops, epochs, batch_size, device)
        op_B = train_modality_jepa(enc_B, xB_t, xB_n, aB, H, m, world.n_ops, epochs, batch_size, device)

        torch.manual_seed(seed + 555)
        s_anchors = torch.randn(256, d, device=device)
        s_test = torch.randn(n_pool, d, device=device)
        enc_A.eval()
        enc_B.eval()
        with torch.no_grad():
            # Global scalar norm standardization (0 paired samples, preserves exact O(m)^H conjugation!)
            zA_unp = enc_A(xA_t[:1024]).cpu().numpy()
            zB_unp = enc_B(xB_t[:1024]).cpu().numpy()
            muA, muB = zA_unp.mean(axis=0, keepdims=True), zB_unp.mean(axis=0, keepdims=True)
            stdA = float(np.sqrt(np.mean((zA_unp - muA) ** 2))) + 1e-6
            stdB = float(np.sqrt(np.mean((zB_unp - muB) ** 2))) + 1e-6

            zA_anc = (enc_A(world.observe_vision(s_anchors)).cpu().numpy() - muA) / stdA
            zB_anc = (enc_B(world.observe_symbolic(s_anchors)).cpu().numpy() - muB) / stdB
            zA_te = (enc_A(world.observe_vision(s_test)).cpu().numpy() - muA) / stdA
            zB_te = (enc_B(world.observe_symbolic(s_test)).cpu().numpy() - muB) / stdB
            opsA_np = op_A.get_R(hard_reflection=True).cpu().numpy()
            opsB_np = op_B.get_R(hard_reflection=True).cpu().numpy()
            if is_sym:
                opsB_np = opsB_np[[1, 2, 0, 3, 4, 5]]

        cand_perms = (
            [p + (3, 4, 5) for p in itertools.permutations([0, 1, 2])] if is_sym else [tuple(range(6))]
        )

        Q_v1_0, _ = align_platonic_morphisms(opsA_np, opsB_np, None, None, [tuple(range(6))])
        r2_v1, t1_v1, t5_v1 = eval_alignment(zA_te, zB_te, Q_v1_0)
        out_metrics[f"{world_tag}_HOLON_v1_0pair"] = {"r2": r2_v1, "top1": t1_v1, "top5": t5_v1}

        for k_p in [1, 3]:
            Q_v2, _ = align_platonic_morphisms(opsA_np, opsB_np, zA_anc[:k_p], zB_anc[:k_p], cand_perms)
            r2_v2, t1_v2, t5_v2 = eval_alignment(zA_te, zB_te, Q_v2)
            out_metrics[f"{world_tag}_HOLON_v2_{k_p}pair"] = {"r2": r2_v2, "top1": t1_v2, "top5": t5_v2}

        for k_p in [1, 3, 10, 64, 256]:
            Xa, Xb = zA_anc[:k_p], zB_anc[:k_p]
            U_p, _, Vt_p = np.linalg.svd(Xb.T @ Xa)
            Q_proc = U_p @ Vt_p
            r2_pr, t1_pr, t5_pr = eval_alignment(zA_te, zB_te, Q_proc)
            out_metrics[f"{world_tag}_Procrustes_{k_p}pair"] = {"r2": r2_pr, "top1": t1_pr, "top5": t5_pr}

            W_ridge = np.linalg.solve(Xa.T @ Xa + 1.0 * np.eye(d), Xa.T @ Xb).T
            r2_rd, t1_rd, t5_rd = eval_alignment(zA_te, zB_te, W_ridge)
            out_metrics[f"{world_tag}_PlatonicRidge_{k_p}pair"] = {"r2": r2_rd, "top1": t1_rd, "top5": t5_rd}

    return out_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="K2-v2 Automorphism-Quotient Platonic Morphism Alignment")
    parser.add_argument("--sanity", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.sanity else "cpu")
    seeds = [42] if args.sanity else args.seeds

    t0 = time.time()
    seed_runs = []
    for s in seeds:
        print(f"\n--- [K2-v2] Running Seed {s} on {device} ---", flush=True)
        res = run_seed(s, device, sanity=args.sanity)
        seed_runs.append(res)
        for k in [
            "Asymmetric_HOLON_v1_0pair",
            "Asymmetric_HOLON_v2_1pair",
            "Asymmetric_PlatonicRidge_10pair",
            "Asymmetric_Procrustes_256pair",
            "Symmetric_S3_HOLON_v1_0pair",
            "Symmetric_S3_HOLON_v2_3pair",
            "Symmetric_S3_PlatonicRidge_10pair",
            "Symmetric_S3_Procrustes_256pair",
        ]:
            d_m = res[k]
            print(
                f"  {k:36s} | R2={d_m['r2']:+.4f} | Top1={d_m['top1']*100:5.1f}% | Top5={d_m['top5']*100:5.1f}%",
                flush=True,
            )

    keys = list(seed_runs[0].keys())
    agg = {
        k: {f"{m}_mean": float(np.mean([r[k][m] for r in seed_runs])) for m in ("r2", "top1", "top5")}
        | {f"{m}_std": float(np.std([r[k][m] for r in seed_runs])) for m in ("r2", "top1", "top5")}
        for k in keys
    }

    go_asym = agg["Asymmetric_HOLON_v2_1pair"]["top1_mean"] > 0.85
    go_sym = agg["Symmetric_S3_HOLON_v2_3pair"]["top1_mean"] > 0.85
    verdict = "GO" if (go_asym and go_sym) else "NO-GO"

    payload = {
        "experiment": "K2-v2",
        "device": str(device),
        "sanity": args.sanity,
        "seeds": seeds,
        "elapsed_minutes": (time.time() - t0) / 60.0,
        "aggregated": agg,
        "gate_checks": {
            "asymmetric_1pair_top1_gt_0.85": go_asym,
            "symmetric_S3_3pair_top1_gt_0.85": go_sym,
            "VERDICT": verdict,
        },
    }
    jpath = out_dir / ("results_k2_v2_sanity.json" if args.sanity else "results_k2_v2.json")
    jpath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[K2-v2] Saved {jpath} | VERDICT = {verdict}", flush=True)


if __name__ == "__main__":
    main()
