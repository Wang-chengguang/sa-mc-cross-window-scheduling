"""Step 4.1 (Upgraded): Train Regularized Ranking + Mean + 10% Quantile Release Predictor.

Upgrades from Round-1 audit:
  1. Compact regularized architecture (hidden_dim=64, Dropout=0.1, AdamW weight_decay=1e-3).
  2. Within-snapshot pairwise ranking loss: directly teaches the network which candidate in a
     snapshot pool yields higher gain, eliminating snapshot-level baseline offset noise.
  3. Decoupled risk criterion in LearnedReleaseScorer:
       - Eligibility gate: g_theta > delta AND q10_theta > -risk_cap
       - Risk-adjusted ranking among eligible candidates: (1 - beta) * g_theta + beta * q10_theta
     This prevents negative 10th-percentile values from collapsing commit frequency to zero.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from _compat import RESEARCH_ROOT


class ReleaseValueNet(nn.Module):
    def __init__(self, in_dim: int = 36, hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.mean_head = nn.Linear(hidden_dim, 1)
        self.q10_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        g = self.mean_head(h).squeeze(-1)
        q = self.q10_head(h).squeeze(-1)
        return g, q


def pinball_loss(y_true: torch.Tensor, y_pred: torch.Tensor, alpha: float = 0.1) -> torch.Tensor:
    u = y_true - y_pred
    return torch.mean(torch.maximum(alpha * u, (alpha - 1.0) * u))


def snapshot_pairwise_ranking_loss(
    g_pred: torch.Tensor, y_true: torch.Tensor, snap_ids: np.ndarray, margin_eps: float = 1e-3
) -> torch.Tensor:
    """Pairwise logistic ranking loss among candidates belonging to the same snapshot."""
    losses = []
    unique_snaps = np.unique(snap_ids)
    for sid in unique_snaps:
        idx = np.where(snap_ids == sid)[0]
        if len(idx) < 2:
            continue
        gp = g_pred[idx]
        yt = y_true[idx]
        diff_y = yt.unsqueeze(1) - yt.unsqueeze(0)
        diff_g = gp.unsqueeze(1) - gp.unsqueeze(0)
        mask = diff_y > margin_eps
        if mask.any():
            losses.append(F.softplus(-diff_g[mask] * 5.0).mean())
    if not losses:
        return torch.tensor(0.0, device=g_pred.device)
    return torch.stack(losses).mean()


class LearnedReleaseScorer:
    """Callable scorer with decoupled eligibility gate (g > delta and q10 > -risk_cap)
    and SPT-residual + risk-adjusted ranking:
        score = spt_weight * spt_norm + (1 - beta) * g + beta * q10
    """

    def __init__(
        self,
        checkpoint_path: Path,
        beta: float = 0.0,
        delta: float = 0.0,
        risk_cap: float = 1.0,
        spt_weight: float = 0.0,
        device: str = "cpu",
    ):
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        self.beta = float(beta)
        self.delta = float(delta)
        self.risk_cap = float(risk_cap)
        self.spt_weight = float(spt_weight)
        self.device = torch.device(device)
        self.mean = np.array(ckpt["scaler_mean"], dtype=np.float32)
        self.std = np.array(ckpt["scaler_std"], dtype=np.float32)
        self.model = ReleaseValueNet(
            in_dim=ckpt["in_dim"],
            hidden_dim=ckpt["hidden_dim"],
            dropout=0.0,
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    def __call__(self, pool: list, ctx: dict):
        if not pool:
            return None
        from core.features_and_baselines import extract_candidate_features

        env = ctx["env"]
        feats = np.stack([extract_candidate_features(env, c) for c in pool], axis=0)
        pool_mean = np.mean(feats, axis=0, keepdims=True)
        pool_mean_rep = np.repeat(pool_mean, len(pool), axis=0)
        x = np.concatenate([feats, pool_mean_rep], axis=1)
        x_norm = (x - self.mean) / self.std

        with torch.no_grad():
            xt = torch.from_numpy(x_norm).to(self.device)
            g, q = self.model(xt)
            g_np = g.cpu().numpy()
            q_np = q.cpu().numpy()

        # Decoupled eligibility gate: expected gain above delta AND bounded downside tail risk
        eligible = [
            i for i in range(len(pool))
            if float(g_np[i]) > self.delta and float(q_np[i]) > -self.risk_cap
        ]
        if not eligible:
            return None

        denom = max(1.0, float(env.max_prcs_time + env.max_tspt_time))

        def _score(i: int) -> float:
            c = pool[i]
            spt_norm = -(c.est_proc_time + c.est_transport_time + c.est_unload_time) / denom
            return (
                self.spt_weight * spt_norm
                + (1.0 - self.beta) * float(g_np[i])
                + self.beta * float(q_np[i])
            )

        best_idx = max(eligible, key=_score)
        return pool[best_idx]


def load_dataset(jsonl_paths: List[Path]) -> list[dict]:
    rows = []
    for p in jsonl_paths:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def train_one_seed(
    rows: list[dict],
    seed: int,
    out_dir: Path,
    *,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    hidden_dim: int = 64,
    lambda_q: float = 1.0,
    lambda_rank: float = 0.25,
    max_epochs: int = 80,
    patience: int = 8,
    val_frac: float = 0.2,
    ablation: str = "full",
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    inst_ids = sorted({r["instance_id"] for r in rows})
    rng = np.random.RandomState(seed + 77)
    perm = rng.permutation(inst_ids)
    n_val = max(1, int(round(len(inst_ids) * val_frac)))
    val_insts = set(perm[:n_val].tolist())
    train_rows = [r for r in rows if r["instance_id"] not in val_insts]
    val_rows = [r for r in rows if r["instance_id"] in val_insts]

    def _build_xy(subset):
        f = np.array([r["features"] for r in subset], dtype=np.float32)
        pm = np.array([r["pool_mean"] for r in subset], dtype=np.float32)
        if ablation == "no_opp":
            f[:, 14:18] = 0.0
            pm[:, 14:18] = 0.0
        elif ablation == "no_transport":
            f[:, 10:14] = 0.0
            pm[:, 10:14] = 0.0
        x = np.concatenate([f, pm], axis=1)
        y = np.array([r["y_norm"] for r in subset], dtype=np.float32)
        sids = np.array([f"{r['snapshot_id']}_sc{r['scenario_id']}" for r in subset])
        return x, y, sids

    x_tr, y_tr, sid_tr = _build_xy(train_rows)
    x_va, y_va, sid_va = _build_xy(val_rows)

    scaler_mean = x_tr.mean(axis=0)
    scaler_std = x_tr.std(axis=0)
    scaler_std[scaler_std < 1e-6] = 1.0

    x_tr_n = torch.from_numpy((x_tr - scaler_mean) / scaler_std)
    y_tr_t = torch.from_numpy(y_tr)
    x_va_n = torch.from_numpy((x_va - scaler_mean) / scaler_std)
    y_va_t = torch.from_numpy(y_va)

    model = ReleaseValueNet(in_dim=x_tr.shape[1], hidden_dim=hidden_dim, dropout=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_loss = float("inf")
    best_state = None
    stagnant = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        opt.zero_grad()
        g_tr, q_tr = model(x_tr_n)
        loss = (
            torch.mean((g_tr - y_tr_t) ** 2)
            + lambda_q * pinball_loss(y_tr_t, q_tr, alpha=0.1)
            + lambda_rank * snapshot_pairwise_ranking_loss(g_tr, y_tr_t, sid_tr)
        )
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            g_va, q_va = model(x_va_n)
            val_loss = float(
                torch.mean((g_va - y_va_t) ** 2)
                + lambda_q * pinball_loss(y_va_t, q_va, alpha=0.1)
            )

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            stagnant = 0
        else:
            stagnant += 1
            if stagnant >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        g_va, q_va = model(x_va_n)
        g_np = g_va.numpy()
        q_np = q_va.numpy()

    # Compute top-1 snapshot selection accuracy (does argmax(g) beat random/mean in snapshot?)
    top1_gains = []
    mean_gains = []
    for sid in np.unique(sid_va):
        idx = np.where(sid_va == sid)[0]
        if len(idx) >= 2:
            best_i = idx[int(np.argmax(g_np[idx]))]
            top1_gains.append(float(y_va[best_i]))
            mean_gains.append(float(np.mean(y_va[idx])))

    q10_coverage = float(np.mean(y_va <= q_np))
    sign_acc = float(np.mean((g_np > 0) == (y_va > 0)))
    corr = float(np.corrcoef(g_np, y_va)[0, 1]) if np.std(g_np) > 1e-8 and np.std(y_va) > 1e-8 else 0.0

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"release_net_{ablation}_seed{seed}.pt"
    torch.save(
        {
            "in_dim": int(x_tr.shape[1]),
            "hidden_dim": hidden_dim,
            "state_dict": best_state,
            "scaler_mean": scaler_mean.tolist(),
            "scaler_std": scaler_std.tolist(),
            "ablation": ablation,
            "seed": seed,
        },
        ckpt_path,
    )

    return {
        "seed": seed,
        "ablation": ablation,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "epochs_run": epoch,
        "best_val_loss": round(best_val_loss, 5),
        "val_sign_acc": round(sign_acc, 4),
        "val_pearson_r": round(corr, 4),
        "val_q10_empirical_coverage": round(q10_coverage, 4),
        "val_top1_vs_pool_mean": round(float(np.mean(top1_gains) - np.mean(mean_gains)), 5) if top1_gains else 0.0,
        "checkpoint": str(ckpt_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train regularized ranking + mean + 10% quantile release predictor.")
    parser.add_argument("--datasets", type=str, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--ablation", type=str, default="full", choices=["full", "no_opp", "no_transport"])
    parser.add_argument("--out-dir", type=str, default=str(RESEARCH_ROOT / "artifacts" / "step4" / "models_r2"))
    args = parser.parse_args()

    rows = load_dataset([Path(p) for p in args.datasets])
    out_dir = Path(args.out_dir)
    results = []
    for s in args.seeds:
        res = train_one_seed(rows, seed=s, out_dir=out_dir, ablation=args.ablation)
        results.append(res)
        print(
            f"[train-R2] seed={s} ({args.ablation}) | val_loss={res['best_val_loss']} | "
            f"sign_acc={res['val_sign_acc']} | r={res['val_pearson_r']} | "
            f"q10_cov={res['val_q10_empirical_coverage']} | top1_lift={res['val_top1_vs_pool_mean']}"
        )

    summary_path = out_dir / f"train_summary_{args.ablation}.json"
    summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[train-R2] Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
