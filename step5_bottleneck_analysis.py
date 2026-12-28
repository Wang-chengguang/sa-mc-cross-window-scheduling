"""Priority 2: Deep Quantitative Analysis of Transportation Bottleneck Intensity vs. Algorithm Gain.

Computes:
  1. Regime-level correlation across M=20, AGV in {4, 6, 8, 10, 15} (AGV/Machine ratio & transport scarcity vs gain).
  2. Instance-level correlation on CONF_P1_ABL_SEEDS_M20T6_J50_n20 (n=20 unseen):
     B1 baseline tail transport bottleneck intensity (mean_tail_rho_t) vs per-instance SA-MC makespan gain
     and tail transport-wait reduction over B3_all_open.
  3. Generates publication-quality 2-panel figure: fig8_bottleneck_correlation.png/.pdf
     and JSON report: artifacts/step5/P2_bottleneck_gain_analysis.json.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from _compat import RESEARCH_ROOT

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 10.0,
    "axes.titlesize": 10.5,
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def main() -> None:
    d = RESEARCH_ROOT / "artifacts" / "step5"
    fig_dir = d / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Cross-regime scarcity intensity (M / AGV ratio = machines per AGV) vs algorithm gains
    agvs = [4, 6, 8, 10, 15]
    ratios = [20.0 / a for a in agvs]  # higher = tighter transport bottleneck!
    g_b1, g_spt, g_b3, tw_drop = [], [], [], []
    regime_rows = []
    for a, rat in zip(agvs, ratios):
        j = json.loads((d / f"P1_MC_M20T{a}_J50_summary.json").read_text(encoding="utf-8"))
        sa = j["SA_MC_no_wait"]
        b3 = j["B3_all_open"]
        gain_vs_b3 = 100.0 * (b3["mean_makespan"] - sa["mean_makespan"]) / b3["mean_makespan"]
        tw_red = (b3["mean_tail_transport_wait_rate"] - sa["mean_tail_transport_wait_rate"]) * 100.0
        g_b1.append(sa["gain_vs_B1_pct"])
        g_spt.append(sa["gain_vs_B5_spt_pct"])
        g_b3.append(gain_vs_b3)
        tw_drop.append(tw_red)
        regime_rows.append({
            "agvs": a,
            "machines_per_agv": round(rat, 3),
            "gain_vs_B1_pct": round(sa["gain_vs_B1_pct"], 3),
            "gain_vs_B5_spt_pct": round(sa["gain_vs_B5_spt_pct"], 3),
            "gain_vs_B3_pct": round(gain_vs_b3, 3),
            "tail_transport_wait_reduction_vs_B3_pp": round(tw_red, 2),
        })

    r_b1, p_b1 = stats.pearsonr(ratios, g_b1)
    r_spt, p_spt = stats.pearsonr(ratios, g_spt)
    r_b3, p_b3 = stats.pearsonr(ratios, g_b3)
    rho_b1, sp_b1 = stats.spearmanr(ratios, g_b1)
    rho_spt, sp_spt = stats.spearmanr(ratios, g_spt)

    # 2. Instance-level correlation on n=20 confirmatory unseen instances
    inst_csv = d / "CONF_P1_ABL_SEEDS_M20T6_J50_n20_detailed.csv"
    inst_stats = {}
    xs_rho, ys_gain_b1, ys_gain_b3, ys_tw_red = [], [], [], []
    if inst_csv.exists():
        rows = list(csv.DictReader(inst_csv.open(encoding="utf-8")))
        by = {}
        for r in rows:
            by.setdefault(r["method"], {})[int(r["instance_id"])] = r
        ids = sorted(by["B1_strict"].keys())
        for i in ids:
            b1_mk = float(by["B1_strict"][i]["makespan"])
            b3_mk = float(by["B3_all_open"][i]["makespan"])
            sa_mk = float(by["SA_MC_s42"][i]["makespan"])
            rho_t = float(by["B1_strict"][i]["mean_tail_rho_t"])
            tw_b3 = float(by["B3_all_open"][i]["tail_transport_wait_rate"]) * 100.0
            tw_sa = float(by["SA_MC_s42"][i]["tail_transport_wait_rate"]) * 100.0
            xs_rho.append(rho_t)
            ys_gain_b1.append(100.0 * (b1_mk - sa_mk) / b1_mk)
            ys_gain_b3.append(100.0 * (b3_mk - sa_mk) / b3_mk)
            ys_tw_red.append(tw_b3 - tw_sa)
        ri_b1, pi_b1 = stats.pearsonr(xs_rho, ys_gain_b1)
        ri_tw, pi_tw = stats.pearsonr(ys_tw_red, ys_gain_b3)
        inst_stats = {
            "n_instances": len(ids),
            "pearson_B1_rhoT_vs_gainB1": {"r": round(float(ri_b1), 4), "p": round(float(pi_b1), 5)},
            "pearson_TW_reduction_vs_gainB3": {"r": round(float(ri_tw), 4), "p": round(float(pi_tw), 5)},
            "mean_TW_reduction_vs_B3_pp": round(float(np.mean(ys_tw_red)), 2),
        }

    report = {
        "regime_sweep": regime_rows,
        "regime_correlations": {
            "machines_per_agv_vs_gain_B1": {"pearson_r": round(float(r_b1), 4), "p": round(float(p_b1), 5), "spearman_rho": round(float(rho_b1), 4)},
            "machines_per_agv_vs_gain_B5_spt": {"pearson_r": round(float(r_spt), 4), "p": round(float(p_spt), 5), "spearman_rho": round(float(rho_spt), 4)},
            "machines_per_agv_vs_gain_B3": {"pearson_r": round(float(r_b3), 4), "p": round(float(p_b3), 5)},
        },
        "instance_level_confirmatory_n20": inst_stats,
    }
    out_json = d / "P2_bottleneck_gain_analysis.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Plot 2-panel Bottleneck Intensity vs Algorithm Gain figure
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # Panel (a): Machines-per-AGV ratio vs Makespan Gain over B1, B5-SPT, B3-AllOpen
    ax0 = axes[0]
    ax0.plot(ratios, g_b1, marker="o", lw=2.1, color="#1B365D", label=f"Gain vs. B1 Strict (r={r_b1:.3f}, p={p_b1:.4f})")
    ax0.plot(ratios, g_spt, marker="D", lw=2.1, color="#0F766E", label=f"Gain vs. B5-SPT (r={r_spt:.3f}, p={p_spt:.4f})")
    ax0.plot(ratios, g_b3, marker="^", lw=2.0, color="#B45309", label=f"Gain vs. B3 All-Open (r={r_b3:.3f}, p={p_b3:.4f})")
    ax0.axhline(0.0, color="#64748B", lw=0.8, ls="--")
    for x_r, a, y1 in zip(ratios, agvs, g_b1):
        ax0.annotate(f"T={a}", (x_r, y1), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, fontweight="bold", color="#1B365D")
    ax0.set_xlabel("Transport Bottleneck Ratio (Machines per AGV, M / N_AGV)")
    ax0.set_ylabel("SA-MC Dynamic Makespan Gain (%)")
    ax0.text(0.5, -0.22, "(a) Transport Scarcity vs. Makespan Improvement (M=20)", transform=ax0.transAxes,
             ha="center", va="top", fontsize=10.2, fontweight="bold")
    ax0.set_ylim(-2, max(g_b1) * 1.18)
    ax0.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Panel (b): Instance-level Transport-Wait Reduction vs Makespan Gain over B3 (n=20 unseen)
    ax1 = axes[1]
    if xs_rho:
        ax1.scatter(ys_tw_red, ys_gain_b3, color="#0F766E", alpha=0.85, s=46, edgecolors="#1B365D", linewidths=0.7)
        slope, intercept = np.polyfit(ys_tw_red, ys_gain_b3, 1)
        x_line = np.linspace(min(ys_tw_red), max(ys_tw_red), 50)
        ax1.plot(x_line, slope * x_line + intercept, color="#B45309", lw=1.8, ls="-",
                 label=f"Linear fit (r={inst_stats['pearson_TW_reduction_vs_gainB3']['r']:.3f}, p={inst_stats['pearson_TW_reduction_vs_gainB3']['p']:.4f})")
        ax1.axhline(0.0, color="#64748B", lw=0.8, ls="--")
        ax1.axvline(0.0, color="#64748B", lw=0.8, ls="--")
        ax1.set_xlabel("Tail Transport-Wait Reduction vs. B3 All-Open (pp)")
        ax1.set_ylabel("Makespan Gain vs. B3 All-Open (%)")
        ax1.text(0.5, -0.22, "(b) Mechanism Link: Congestion Relief -> Makespan Gain (n=20)", transform=ax1.transAxes,
                 ha="center", va="top", fontsize=10.2, fontweight="bold")
        ax1.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.tight_layout(rect=[0, 0.06, 1, 1])
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig8_bottleneck_correlation.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"[bottleneck] Saved report to {out_json} and figure to {fig_dir / 'fig8_bottleneck_correlation.png'}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
