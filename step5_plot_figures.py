"""Step 5.4: Generate publication-quality figures (300 DPI PNG + PDF) from Step 5 JSON/CSV artifacts.

Produces:
  1. fig1_main_comparison.png/.pdf   -- Relative makespan gain vs B1 with 95% Bootstrap CI across methods
  2. fig2_tail_mechanism.png/.pdf    -- Tail idle vs locked waiting-material vs active processing breakdown
  3. fig3_feature_weights.png/.pdf   -- Interpretable learned residual feature weights from Direct NES
  4. fig4_generalization.png/.pdf    -- Cross-scale & AGV-ratio generalization (M10T10, M20T6, M20T10, M20T15)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from _compat import RESEARCH_ROOT

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def plot_main_comparison(summary_path: Path, out_dir: Path, title_suffix: str = "") -> None:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    order = [
        ("B1_strict", "B1 (Strict Handover)"),
        ("B4_transport_only", "B4 (Transport Only)"),
        ("SA_MC_no_transport", "SA-MC No-Transport"),
        ("B5_lrc", "B5-LRC"),
        ("B5_bottleneck", "B5-Bottleneck"),
        ("B2_overlap_60", "B2 (Overlap <60)"),
        ("B5_spt", "B5-SPT"),
        ("A_r3_rank", "A-PairedRank"),
        ("A_direct_NES", "A-DirectNES"),
        ("B7_no_window", "B7 (No-Window)"),
        ("SA_MC_full", "SA-MC Full"),
        ("B3_all_open", "B3 (All-Open)"),
        ("SA_MC_static_linear", "SA-MC Static-Linear"),
        ("SA_MC_s102", "SA-MC Dynamic (s102)"),
        ("SA_MC_s42", "SA-MC Dynamic (s42)"),
        ("SA_MC_s202", "SA-MC Dynamic (s202)"),
        ("SA_MC_no_wait", "SA-MC Dynamic (Ours)"),
    ]
    labels, means, err_lo, err_hi, hi_vals, colors = [], [], [], [], [], []
    for key, lbl in order:
        if key not in data:
            continue
        d = data[key]
        m = d["gain_vs_B1_pct"]
        lo, hi = d["gain_vs_B1_CI95"]
        labels.append(lbl)
        means.append(m)
        err_lo.append(max(0.0, m - lo))
        err_hi.append(max(0.0, hi - m))
        hi_vals.append(max(m, hi))
        if key in ("SA_MC_no_wait", "SA_MC_s42", "SA_MC_s102", "SA_MC_s202", "A_direct_NES"):
            colors.append("#1f77b4")
        elif key in ("SA_MC_full", "SA_MC_static_linear"):
            colors.append("#17becf")
        elif key == "B3_all_open":
            colors.append("#9467bd")
        elif key == "B5_spt":
            colors.append("#2ca02c")
        elif key in ("B4_transport_only", "SA_MC_no_transport"):
            colors.append("#d62728")
        else:
            colors.append("#7f7f7f")

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, means, xerr=[err_lo, err_hi], color=colors, alpha=0.88, capsize=3.5,
            error_kw={"elinewidth": 1.3, "ecolor": "#222222"}, height=0.60)
    ax.axvline(0.0, color="#222222", linewidth=0.9, linestyle="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    max_x = max(hi_vals) if hi_vals else 10.0
    pad = max(0.35, max_x * 0.025)
    ax.set_xlim(min(0.0, min(means) - 1.0), max_x + pad * 6.5)
    ax.set_xlabel("Whole-Order Makespan Improvement vs. B1 Strict Handover (%) [95% Bootstrap CI]")
    ax.set_title(f"Cross-Window Scheduling Performance Comparison {title_suffix}".strip(), pad=10)
    # Place text cleanly to the RIGHT of the upper CI whisker (zero overlap with error bars!)
    for i, (m, hi) in enumerate(zip(means, hi_vals)):
        ax.text(hi + pad, i, f"{m:+.2f}%", va="center", ha="left", fontsize=8.8, fontweight="bold", color="#111111")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig1_main_comparison.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_tail_mechanism(summary_path: Path, out_dir: Path, suffix: str = "") -> None:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    order = [
        ("B1_strict", "B1 Strict"),
        ("B4_transport_only", "B4\nTrans-Only"),
        ("SA_MC_no_transport", "SA-MC\nNo-Trans"),
        ("B5_spt", "B5 SPT"),
        ("B3_all_open", "B3 All-Open"),
        ("SA_MC_static_linear", "SA-MC\nStatic"),
        ("SA_MC_s42", "SA-MC\n(s42)"),
        ("SA_MC_s202", "SA-MC\n(s202)"),
        ("SA_MC_no_wait", "SA-MC Dynamic\n(Ours)"),
    ]
    has_6way = any("mean_tail_proc_rate" in data.get(k, {}) for k, _ in order)
    labels = []
    if has_6way:
        proc, idle, twait, bwait, maint, fail = [], [], [], [], [], []
        for k, lbl in order:
            if k not in data or "mean_tail_proc_rate" not in data[k]:
                continue
            d = data[k]
            if (d["mean_tail_proc_rate"] + d["mean_tail_idle_rate"] + d["mean_tail_transport_wait_rate"]) < 0.01:
                continue
            labels.append(lbl)
            proc.append(d["mean_tail_proc_rate"] * 100.0)
            twait.append(d["mean_tail_transport_wait_rate"] * 100.0)
            bwait.append(d["mean_tail_boundary_wait_rate"] * 100.0)
            idle.append(d["mean_tail_idle_rate"] * 100.0)
            maint.append(d["mean_tail_maint_rate"] * 100.0)
            fail.append(d["mean_tail_failure_rate"] * 100.0)
        x = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(8.8, 4.9))
        b = np.zeros(len(labels))
        segments = [
            (proc, "Active Processing", "#2ca02c"),
            (twait, "Transport Wait", "#ff7f0e"),
            (bwait, "Boundary Wait", "#9467bd"),
            (idle, "True Idle", "#d62728"),
            (maint, "Maintenance", "#1f77b4"),
            (fail, "Failure Downtime", "#333333"),
        ]
        for vals, lbl, col in segments:
            arr = np.array(vals)
            ax.bar(x, arr, bottom=b, label=lbl, color=col, alpha=0.88, width=0.58, edgecolor="white", linewidth=0.5)
            # Annotate sizable segments (>11%) cleanly centered inside each bar
            for xi, v, bi in zip(x, arr, b):
                if v >= 11.5:
                    ax.text(xi, bi + v / 2.0, f"{v:.1f}%", ha="center", va="center",
                            fontsize=8.2, fontweight="bold", color="white")
            b = b + arr
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=0, ha="center")
        ax.set_ylabel("Exact 6-Way Tail Machine Time (%)")
        ax.set_ylim(0, 105)
        ax.set_title(f"Exact 6-Way Tail Resource Conservation {suffix}".strip(), pad=42)
        # Place legend cleanly ABOVE the axes so it NEVER overlaps any bar!
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), frameon=False, ncol=3, fontsize=8.8)
        fig.tight_layout()
        fname = f"fig2_tail_mechanism_6way{suffix.replace(' ', '_')}" if suffix else "fig2_tail_mechanism"
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"{fname}.{ext}", bbox_inches="tight")
        plt.close(fig)
        return

    idle, wait_mat, active = [], [], []
    for k, lbl in order:
        if k not in data or "mean_tail_wait_mat_rate" not in data[k]:
            continue
        i_r = data[k]["mean_tail_idle_rate"] * 100.0
        w_r = data[k]["mean_tail_wait_mat_rate"] * 100.0
        a_r = max(0.0, 100.0 - i_r - w_r)
        labels.append(lbl)
        idle.append(i_r)
        wait_mat.append(w_r)
        active.append(a_r)

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.bar(x, active, label="Active Processing", color="#2ca02c", alpha=0.85)
    ax.bar(x, wait_mat, bottom=active, label="Locked Waiting Material", color="#ff7f0e", alpha=0.85)
    ax.bar(x, idle, bottom=np.array(active) + np.array(wait_mat), label="True Uncommitted Idle", color="#d62728", alpha=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Tail-Interval Machine Time Breakdown (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Tail-Interval Resource Utilization Decomposition")
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig2_tail_mechanism.{ext}")
    plt.close(fig)


def plot_feature_weights(policy_path: Path, out_dir: Path) -> None:
    dp = json.loads(policy_path.read_text(encoding="utf-8"))
    weights = dp["feature_weights_named"]
    items = sorted(weights.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10]
    items.reverse()
    names = [k for k, _ in items]
    vals = [v for _, v in items]
    colors = ["#1f77b4" if v >= 0 else "#d62728" for v in vals]

    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    y = np.arange(len(names))
    ax.barh(y, vals, color=colors, alpha=0.88, height=0.62)
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("Learned Residual Policy Weight (Direct NES)")
    ax.set_title("Top-10 Interpretable Feature Weights Learned by Direct NES")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig3_feature_weights.{ext}")
    plt.close(fig)


def plot_state_aware_dynamics(model_path: Path, out_dir: Path) -> None:
    """Plot how dynamic candidate weights w(s) and Q_wait(s) adapt between low vs high transport load rho_T."""
    from core.state_aware_policy import CAND_FEATURE_NAMES, StateAwareDynamicScorer

    sa = json.loads(model_path.read_text(encoding="utf-8"))
    scorer = StateAwareDynamicScorer(
        params=np.array(sa.get("params_final", sa.get("params")), dtype=np.float32),
        hidden_dim=int(sa.get("hidden_dim", 8)),
        ablation=sa.get("ablation", "full"),
    )
    # Compare low transport load (rho_T=0.2) vs high transport load (rho_T=2.0) at nominal shop state
    s_low = np.array([0.2, 0.5, 0.4, 0.85, 0.85, 1.0], dtype=np.float32)
    s_high = np.array([2.0, 0.5, 0.4, 0.85, 0.85, 1.0], dtype=np.float32)
    w_low, q_low = scorer.compute_dynamic_weights_and_wait(s_low)
    w_high, q_high = scorer.compute_dynamic_weights_and_wait(s_high)

    y = np.arange(len(CAND_FEATURE_NAMES))
    h = 0.36
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.barh(y - h / 2, w_low, height=h, label=f"Low Transport Load (rho_T=0.2, Q_wait={q_low:.2f})", color="#2ca02c", alpha=0.85)
    ax.barh(y + h / 2, w_high, height=h, label=f"High Transport Load (rho_T=2.0, Q_wait={q_high:.2f})", color="#d62728", alpha=0.85)
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(CAND_FEATURE_NAMES)
    ax.set_xlabel("Dynamic Candidate Weight w(s)")
    ax.set_title("State-Dependent Candidate Weight Adaptation Under Transport Scarcity")
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig3_state_aware_dynamics.{ext}")
    plt.close(fig)


def plot_agv_scarcity_sweep(sweep_files: dict[int, Path], out_dir: Path) -> None:
    """Plot paired M=20 makespan improvement vs B1 and vs B5_spt across AGV counts."""
    agvs = sorted(sweep_files.keys())
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
    curves = [
        ("B3_all_open", "B3 All-Open", "#9467bd", "^"),
        ("B5_spt", "B5 SPT", "#2ca02c", "o"),
        ("B7_no_window", "B7 No-Window", "#7f7f7f", "s"),
        ("SA_MC_full", "SA-MC Full (Ours)", "#1f77b4", "D"),
        ("SA_MC_no_wait", "SA-MC No-Wait", "#17becf", "P"),
    ]
    for mk, lbl, col, marker in curves:
        xs, y_b1, y_spt = [], [], []
        for a in agvs:
            d = json.loads(sweep_files[a].read_text(encoding="utf-8"))
            if mk in d:
                xs.append(a)
                y_b1.append(d[mk]["gain_vs_B1_pct"])
                y_spt.append(d[mk]["gain_vs_B5_spt_pct"])
        if xs:
            axes[0].plot(xs, y_b1, marker=marker, linewidth=2.0, label=lbl, color=col)
            if mk != "B5_spt":
                axes[1].plot(xs, y_spt, marker=marker, linewidth=2.0, label=lbl, color=col)
    axes[0].axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    axes[0].set_xticks(agvs)
    axes[0].set_xlabel("Number of AGVs (M=20, J=50, Paired Instances)")
    axes[0].set_ylabel("Makespan Gain vs. B1 Strict (%)")
    axes[0].text(0.5, -0.22, "(a) Gain vs. B1 Strict Across AGV Scarcity", transform=axes[0].transAxes,
                 ha="center", va="top", fontsize=10.5, fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8.5)

    axes[1].axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    axes[1].set_xticks(agvs)
    axes[1].set_xlabel("Number of AGVs (M=20, J=50, Paired Instances)")
    axes[1].set_ylabel("Additional Gain vs. B5-SPT (%)")
    axes[1].text(0.5, -0.22, "(b) Marginal Gain over B5-SPT Across AGV Scarcity", transform=axes[1].transAxes,
                 ha="center", va="top", fontsize=10.5, fontweight="bold")
    axes[1].legend(frameon=False, fontsize=8.5)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig6_agv_scarcity_sweep.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_generalization(summary_files: dict[str, Path], out_dir: Path) -> None:
    configs = list(summary_files.keys())
    methods = [
        ("B4_transport_only", "B4 Trans-Only", "#d62728"),
        ("B5_bottleneck", "B5 Bottleneck", "#ff7f0e"),
        ("B5_spt", "B5 SPT", "#2ca02c"),
        ("A_direct_NES", "A DirectNES (Ours)", "#1f77b4"),
    ]
    x = np.arange(len(configs))
    width = 0.19
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    for idx, (mk, mlbl, col) in enumerate(methods):
        vals = []
        valid_x = []
        missing_x = []
        for c_i, cfg in enumerate(configs):
            d = json.loads(summary_files[cfg].read_text(encoding="utf-8"))
            pos = x[c_i] + (idx - 1.5) * width
            if mk in d:
                valid_x.append(pos)
                vals.append(d[mk]["gain_vs_B1_pct"])
            else:
                missing_x.append(pos)
        if valid_x:
            ax.bar(valid_x, vals, width=width, label=mlbl, color=col, alpha=0.88)
        for mx in missing_x:
            ax.text(mx, 0.3, "N/A", ha="center", va="bottom", fontsize=7, color="#666666", rotation=90)
    ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(configs)
    ax.set_ylabel("Makespan Improvement vs. B1 Strict (%)")
    ax.set_title("Cross-Scale & AGV-Ratio Generalization (Zero-Shot Transfer)")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig4_generalization.{ext}")
    plt.close(fig)


def plot_sensitivity(step5_dir: Path, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))

    # Left: Window size sensitivity (tau = 150, 300, 600)
    w_files = [
        (150, step5_dir / "S_W150_M10T10_J50_summary.json"),
        (300, step5_dir / "P3_M10T10_J50_summary.json"),
        (600, step5_dir / "S_W600_M10T10_J50_summary.json"),
    ]
    if all(p.exists() for _, p in w_files):
        taus = [w for w, _ in w_files]
        for mk, lbl, col, marker in [
            ("B1_strict", "B1 Strict", "#7f7f7f", "s"),
            ("B4_transport_only", "B4 Trans-Only", "#d62728", "^"),
            ("B5_spt", "B5 SPT", "#2ca02c", "o"),
            ("A_direct_NES", "A DirectNES (Ours)", "#1f77b4", "D"),
        ]:
            vals = [json.loads(p.read_text(encoding="utf-8"))[mk]["mean_makespan"] for _, p in w_files]
            axes[0].plot(taus, vals, marker=marker, linewidth=2.0, label=lbl, color=col)
        axes[0].set_xticks(taus)
        axes[0].set_xlabel(r"Nominal Window Length $\tau$")
        axes[0].set_ylabel("Mean Whole-Order Makespan")
        axes[0].text(0.5, -0.22, "(a) Sensitivity to Window Length (M10T10, J50)", transform=axes[0].transAxes,
                     ha="center", va="top", fontsize=10.5, fontweight="bold")
        axes[0].legend(frameon=False)

    # Right: Processing noise sensitivity (noise = 0, 5, 10)
    n_files = [
        (0, step5_dir / "S_N0_M10T10_J50_summary.json"),
        (5, step5_dir / "P3_M10T10_J50_summary.json"),
        (10, step5_dir / "S_N10_M10T10_J50_summary.json"),
    ]
    if all(p.exists() for _, p in n_files):
        noises = [n for n, _ in n_files]
        for mk, lbl, col, marker in [
            ("B1_strict", "B1 Strict", "#7f7f7f", "s"),
            ("B5_spt", "B5 SPT", "#2ca02c", "o"),
            ("A_direct_NES", "A DirectNES (Ours)", "#1f77b4", "D"),
        ]:
            vals = [json.loads(p.read_text(encoding="utf-8"))[mk]["mean_makespan"] for _, p in n_files]
            axes[1].plot(noises, vals, marker=marker, linewidth=2.0, label=lbl, color=col)
        axes[1].set_xticks(noises)
        axes[1].set_xlabel("Processing Time Noise Half-Width")
        axes[1].set_ylabel("Mean Whole-Order Makespan")
        axes[1].text(0.5, -0.22, "(b) Sensitivity to Processing Noise (M10T10, J50)", transform=axes[1].transAxes,
                     ha="center", va="top", fontsize=10.5, fontweight="bold")
        axes[1].legend(frameon=False)

    fig.tight_layout(rect=[0, 0.05, 1, 1])
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig5_sensitivity.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_confirmatory_emadrl_scale(step5_dir: Path, out_dir: Path) -> None:
    """3-panel synthesis: (a) Confirmatory n=20 unseen, (b) Frozen EMADRL PPO n=10, (c) Zero-shot 2x scale J100 n=10."""
    p_conf = step5_dir / "CONF_P1_ABL_SEEDS_M20T6_J50_n20_summary.json"
    p_emadrl = step5_dir / "P2_EMADRL_M20T6_J50_n10_summary.json"
    p_j100 = step5_dir / "CONF_P2_M20T6_J100_n10_summary.json"
    if not (p_conf.exists() and p_emadrl.exists() and p_j100.exists()):
        return

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.5))
    method_order = [
        ("B5_spt", "B5-SPT", "#2ca02c"),
        ("B7_no_window", "B7 No-Win", "#7f7f7f"),
        ("B3_all_open", "B3 All-Open", "#9467bd"),
        ("SA_MC_s42", "SA-MC\n(s42)", "#17becf"),
        ("SA_MC_s202", "SA-MC\n(s202)", "#1f77b4"),
    ]
    panels = [
        (axes[0], json.loads(p_conf.read_text(encoding="utf-8")), "(a) Confirmatory Unseen\n(M20T6, J50, n=20)"),
        (axes[1], json.loads(p_emadrl.read_text(encoding="utf-8")), "(b) Frozen Original EMADRL\nLower-Level PPO (M20T6, n=10)"),
        (axes[2], json.loads(p_j100.read_text(encoding="utf-8")), "(c) Zero-Shot 2x Scale\n(M20T6, J100, n=10)"),
    ]
    for ax, d, title in panels:
        xs = np.arange(len(method_order))
        means, elo, ehi, cols, lbls = [], [], [], [], []
        for mk, mlbl, col in method_order:
            m = d[mk]["gain_vs_B1_pct"]
            lo, hi = d[mk]["gain_vs_B1_CI95"]
            means.append(m)
            elo.append(max(0.0, m - lo))
            ehi.append(max(0.0, hi - m))
            cols.append(col)
            lbls.append(mlbl)
        ax.bar(xs, means, yerr=[elo, ehi], color=cols, alpha=0.88, width=0.58, capsize=3.5,
               error_kw={"elinewidth": 1.2, "ecolor": "#222222"})
        top_y = max(m + eh for m, eh in zip(means, ehi))
        ax.set_ylim(0, top_y * 1.24)
        for xi, m, eh in zip(xs, means, ehi):
            ax.text(xi, m + eh + top_y * 0.03, f"+{m:.1f}%", ha="center", va="bottom",
                    fontsize=8.2, fontweight="bold", color="#111111")
        ax.set_xticks(xs)
        ax.set_xticklabels(lbls, fontsize=8.8)
        ax.set_ylabel("Makespan Gain vs. B1 Strict (%)")
        ax.text(0.5, -0.22, title, transform=ax.transAxes, ha="center", va="top", fontsize=10.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig7_confirmatory_emadrl_scale.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    step5_dir = RESEARCH_ROOT / "artifacts" / "step5"
    fig_dir = step5_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Use Priority 1 final confirmatory n=20 M20T6 (with ablations & 3 seeds & fixed boundary_wait) as headline Fig. 1 & Fig. 2
    conf_p1 = step5_dir / "CONF_P1_ABL_SEEDS_M20T6_J50_n20_summary.json"
    conf_summary = step5_dir / "CONF_M20T6_J50_n20_summary.json"
    main_summary = step5_dir / "P3_M10T10_J50_summary.json"
    if conf_p1.exists():
        plot_main_comparison(conf_p1, fig_dir, title_suffix="(M20T6, J50, Confirmatory n=20, 3 Seeds & Ablations)")
        plot_tail_mechanism(conf_p1, fig_dir)
    elif conf_summary.exists():
        plot_main_comparison(conf_summary, fig_dir, title_suffix="(M20T6, J50, Confirmatory Unseen n=20)")
        plot_tail_mechanism(conf_summary, fig_dir, suffix="(M20T6, n=20)")
        plot_tail_mechanism(conf_summary, fig_dir)
    elif main_summary.exists():
        plot_main_comparison(main_summary, fig_dir, title_suffix="(M10T10, J50, Test Split)")
        plot_tail_mechanism(main_summary, fig_dir)

    plot_confirmatory_emadrl_scale(step5_dir, fig_dir)

    pol_path = RESEARCH_ROOT / "artifacts" / "step4" / "direct_policy" / "direct_policy_M10T10_J50_seed42.json"
    if pol_path.exists():
        plot_feature_weights(pol_path, fig_dir)

    gen_map = {}
    for label, fname in [
        ("M10T10\n(n=10)", "P3_M10T10_J50_summary.json"),
        ("M20T6\n(Tight, n=10)", "P4_M20T6_J50_n10_summary.json"),
        ("M20T10\n(2x Mach)", "P3_M20T10_J50_summary.json"),
        ("M20T15\n(High AGV)", "P4_M20T15_J50_summary.json"),
        ("M36T20\n(Industrial)", "P4_M36T20_J50_summary.json"),
    ]:
        p = step5_dir / fname
        if p.exists():
            gen_map[label] = p
    if len(gen_map) >= 2:
        plot_generalization(gen_map, fig_dir)

    plot_sensitivity(step5_dir, fig_dir)

    # P1 v2 figures: State-aware dynamics, 6-way tail conservation, and M20 AGV scarcity sweep
    sa_mc_full = RESEARCH_ROOT / "artifacts" / "step5_v2" / "models" / "state_aware_mc_full_M20T6_J50_seed42.json"
    if sa_mc_full.exists():
        plot_state_aware_dynamics(sa_mc_full, fig_dir)

    sweep_map = {}
    for agv in (4, 6, 8, 10, 15):
        p = step5_dir / f"P1_MC_M20T{agv}_J50_summary.json"
        if p.exists():
            sweep_map[agv] = p
    if len(sweep_map) >= 2:
        plot_agv_scarcity_sweep(sweep_map, fig_dir)
    if 6 in sweep_map:
        plot_tail_mechanism(sweep_map[6], fig_dir, suffix="(M20T6_MC)")

    print(f"[figures] Generated publication figures in: {fig_dir}")


if __name__ == "__main__":
    main()
