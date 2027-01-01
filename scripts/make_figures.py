#!/usr/bin/env python3
"""Publication-Grade ACM SIGMOD Vector-PDF Figure Generator for AcyCluDB."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

OI = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "skyblue": "#56B4E9",
    "black": "#111111",
    "grey": "#666666",
}


def configure_sigmod_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.4,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "grid.linewidth": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 300,
            "savefig.dpi": 300,
        }
    )


def make_fig_buffer_race(summary: Dict[str, Any], out_path: Path) -> None:
    exp1 = summary["exp1_buffer_showdown"]
    normal = exp1["regimes"]["normal_bursty"]
    adv = exp1["regimes"]["adversarial_shift"]
    policies = ["LRU", "Static-Partition", "HALF", "BUFFEREDHEAD", "Learned-HALF"]
    short_labels = ["LRU", "Static-\nPart.", "HALF", "BUF-\nHEAD", "Learned-\nHALF"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.65))
    fig.subplots_adjust(wspace=0.28, bottom=0.22, top=0.84, left=0.08, right=0.98)

    x = np.arange(len(policies))
    w = 0.36
    norm_means = [normal["policies"][p]["empirical_competitive_ratio"]["mean"] for p in policies]
    norm_stds = [normal["policies"][p]["empirical_competitive_ratio"]["std"] for p in policies]
    adv_means = [adv["policies"][p]["empirical_competitive_ratio"]["mean"] for p in policies]
    adv_stds = [adv["policies"][p]["empirical_competitive_ratio"]["std"] for p in policies]

    ax1.bar(x - w / 2, norm_means, w, yerr=norm_stds, capsize=2.2, color=OI["blue"], edgecolor="#222222", linewidth=0.5, label="Normal Bursty")
    ax1.bar(x + w / 2, adv_means, w, yerr=adv_stds, capsize=2.2, color=OI["orange"], edgecolor="#222222", linewidth=0.5, hatch="//", label="Adversarial Shift")
    ax1.axhline(1.0, color=OI["black"], linestyle=":", linewidth=1.0, label="Offline Oracle (1.0×)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels)
    ax1.set_ylabel("Empirical Competitive Ratio (↓)")
    ax1.set_title("(a) Competitive Ratio vs. Offline Oracle")
    ax1.set_ylim(0.85, max(max(norm_means), max(adv_means)) * 1.18)
    ax1.legend(loc="upper right", ncol=1, handlelength=1.4)
    ax1.annotate(f"{norm_means[-1]:.2f}×", xy=(x[-1] - w / 2, norm_means[-1]), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=OI["blue"])

    curve_styles = {
        "LRU": (OI["vermillion"], "-", 1.7),
        "HALF": (OI["orange"], "--", 1.5),
        "BUFFEREDHEAD": (OI["purple"], "-.", 1.5),
        "Learned-HALF": (OI["green"], "-", 2.0),
    }
    curves = normal["thrash_curves"]
    max_step = curves["LRU"]["steps"][-1]
    for p, (col, ls, lw) in curve_styles.items():
        ax2.plot(np.asarray(curves[p]["steps"]) / 1000.0, np.asarray(curves[p]["thrash_mean"]), color=col, linestyle=ls, linewidth=lw, label=p)

    ax2.axvspan(0.18 * max_step / 1000.0, 0.30 * max_step / 1000.0, color=OI["skyblue"], alpha=0.14)
    ax2.axvspan(0.48 * max_step / 1000.0, 0.60 * max_step / 1000.0, color=OI["skyblue"], alpha=0.14)
    ax2.axvspan(0.76 * max_step / 1000.0, 0.88 * max_step / 1000.0, color=OI["skyblue"], alpha=0.14, label="10× Burst Window")
    ax2.set_xlabel("Stream Tuples Processed (×10³)")
    ax2.set_ylabel("Cumulative Thrash Count (↓)")
    ax2.set_title("(b) Thrashing Under Bursty Arrivals")
    ax2.legend(loc="upper left", ncol=2, columnspacing=0.9, handlelength=1.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig_mvcc_bandit(summary: Dict[str, Any], out_path: Path) -> None:
    exp2 = summary["exp2_mvcc_forensics"]["strategies"]
    exp3 = summary["exp3_quality_bandit"]["workloads"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75))
    fig.subplots_adjust(wspace=0.34, bottom=0.22, top=0.84, left=0.08, right=0.97)

    strats = ["In-Place (FF=100)", "In-Place HOT (FF=65)", "Partition-Swap", "AutoCompact-Bandit"]
    s_labels = ["In-Place\n(FF=100)", "In-Place\nHOT (65)", "Partition-\nSwap", "AutoCompact\nBandit"]
    x = np.arange(len(strats))
    w = 0.36
    wal_m = [exp2[s]["wal_mb"]["mean"] for s in strats]
    wal_s = [exp2[s]["wal_mb"]["std"] for s in strats]
    dead_m = [exp2[s]["n_dead_tup"]["mean"] for s in strats]
    dead_s = [exp2[s]["n_dead_tup"]["std"] for s in strats]

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1.bar(x - w / 2, wal_m, w, yerr=wal_s, capsize=2.0, color=OI["blue"], edgecolor="#222222", linewidth=0.5, label="WAL Generated (MB)")
    ax1_r.bar(x + w / 2, dead_m, w, yerr=dead_s, capsize=2.0, color=OI["vermillion"], edgecolor="#222222", linewidth=0.5, hatch="///", label="Dead Tuples (n_dead_tup)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(s_labels)
    ax1.set_ylabel("WAL Generated (MB, ↓)", color=OI["blue"])
    ax1_r.set_ylabel("Dead Tuples (↓)", color=OI["vermillion"])
    ax1.set_title("(a) PostgreSQL 17 MVCC Write-Amplification")
    ax1.set_ylim(0, max(wal_m) * 1.24)
    ax1_r.set_ylim(0, max(dead_m) * 1.24)
    ax1_r.grid(False)
    ax1_r.annotate("0 dead", xy=(x[2] + w / 2, 0), xytext=(0, 6), textcoords="offset points", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=OI["green"])
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.0)

    wls = ["Separated", "Overlap", "Drift", "Outliers", "Seeds", "KDD-99"]
    xw = np.arange(len(wls))
    st_ari = [exp3[wl]["static_compaction"]["macro_ari"]["mean"] for wl in wls]
    st_std = [exp3[wl]["static_compaction"]["macro_ari"]["std"] for wl in wls]
    bd_ari = [exp3[wl]["autocompact_bandit"]["macro_ari"]["mean"] for wl in wls]
    bd_std = [exp3[wl]["autocompact_bandit"]["macro_ari"]["std"] for wl in wls]

    ax2.bar(xw - w / 2, st_ari, w, yerr=st_std, capsize=2.0, color=OI["orange"], edgecolor="#222222", linewidth=0.5, label="Static Compaction")
    ax2.bar(xw + w / 2, bd_ari, w, yerr=bd_std, capsize=2.0, color=OI["green"], edgecolor="#222222", linewidth=0.5, label="AutoCompact-Bandit")
    ax2.set_xticks(xw)
    ax2.set_xticklabels(wls, rotation=16, ha="right")
    ax2.set_ylabel("Macro-ARI (↑)")
    ax2.set_ylim(0.0, 1.15)
    ax2.set_title("(b) Cluster Quality & Seeds ARI Recovery")
    ax2.legend(loc="lower left", fontsize=7.2)

    seeds_idx = wls.index("Seeds")
    delta_seeds = bd_ari[seeds_idx] - st_ari[seeds_idx]
    ax2.annotate(
        f"Seeds\n+{delta_seeds:.2f} ARI",
        xy=(seeds_idx + w / 2, bd_ari[seeds_idx]),
        xytext=(seeds_idx - 1.15, min(1.07, bd_ari[seeds_idx] + 0.22)),
        arrowprops=dict(arrowstyle="->", color=OI["black"], lw=0.9),
        fontsize=7.3,
        fontweight="bold",
        color=OI["green"],
        ha="center",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig_evoguard_drift(summary: Dict[str, Any], out_path: Path) -> None:
    evo = summary["exp4_evoguard_recovery"]["evoguard_kdd"]
    tl: List[Dict[str, Any]] = evo["timeline"]
    buckets = np.array([d["bucket"] for d in tl])
    w2 = np.array([d["wasserstein"] for d in tl])
    thresh = np.array([d["threshold"] for d in tl])
    m_add = np.array([d["m_added"] for d in tl])
    m_del = np.array([d["m_deleted"] for d in tl])
    m_ret = np.array([d["m_retained"] for d in tl])
    alerts = np.array([d["alert"] for d in tl], dtype=bool)
    truths = [d["ground_truth"] for d in tl]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.0, 2.95), sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0]})
    fig.subplots_adjust(hspace=0.14, bottom=0.15, top=0.91, left=0.09, right=0.98)

    attack_colors = {
        "neptune": (OI["vermillion"], "neptune (SYN Flood)"),
        "smurf": (OI["purple"], "smurf (ICMP Flood)"),
        "portsweep": (OI["orange"], "portsweep (Recon)"),
    }
    seen_spans = set()
    i = 0
    while i < len(truths):
        atk = truths[i]
        if atk != "normal":
            j = i
            while j < len(truths) and truths[j] == atk:
                j += 1
            col, lbl = attack_colors.get(atk, (OI["grey"], atk))
            ax1.axvspan(buckets[i] - 0.5, buckets[j - 1] + 0.5, color=col, alpha=0.14)
            ax2.axvspan(buckets[i] - 0.5, buckets[j - 1] + 0.5, color=col, alpha=0.11)
            if atk not in seen_spans:
                seen_spans.add(atk)
                ax1.text(0.5 * (buckets[i] + buckets[j - 1]), max(w2) * 1.05, lbl, ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=col)
            i = j
        else:
            i += 1

    ax1.plot(buckets, w2, color=OI["blue"], linewidth=1.6, label=r"Moment-$W_2$ Drift")
    ax1.plot(buckets, thresh, color=OI["black"], linestyle="--", linewidth=1.1, label=r"Adaptive $z$-Threshold")
    ax1.scatter(buckets[alerts], w2[alerts], color=OI["vermillion"], marker="^", s=22, zorder=5, label="EvoGuard Alert")
    ax1.set_ylabel(r"Moment-$W_2$ Drift")
    ax1.set_ylim(0, max(w2) * 1.24)
    ax1.legend(loc="upper right", ncol=3, fontsize=7.1, handlelength=1.4)
    ax1.set_title(
        f"EvoGuard KDD-99 Radar (F1={evo['f1']['mean']:.3f}, Top-3 Attr. Acc.={evo['top3_attribution_accuracy']['mean']*100:.1f}%, Latency={evo['mean_detection_latency_buckets']['mean']:.2f} buckets)",
        pad=11,
    )

    ax2.bar(buckets, m_ret, width=0.72, color=OI["blue"], alpha=0.75, label=r"$M_{\mathrm{retained}}$")
    ax2.bar(buckets, m_del, width=0.72, bottom=m_ret, color=OI["orange"], alpha=0.85, label=r"$M_{\mathrm{deleted}}$")
    ax2.bar(buckets, m_add, width=0.72, bottom=m_ret + m_del, color=OI["vermillion"], alpha=0.92, label=r"$M_{\mathrm{added}}$ (Novelty)")
    ax2.set_xlabel("PostgreSQL Stream Bucket ID")
    ax2.set_ylabel("SQL Lineage Count")
    ax2.legend(loc="upper right", ncol=3, fontsize=7.1, handlelength=1.2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ACM SIGMOD Vector-PDF Figures")
    parser.add_argument("--input", default=str(REPO_ROOT / "results" / "sigmod_eval" / "summary.json"))
    parser.add_argument("--outdir", default=str(REPO_ROOT / "paper" / "figures"))
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Summary JSON not found at {in_path}. Run `python scripts/sigmod_eval.py` first.")

    summary = json.loads(in_path.read_text(encoding="utf-8"))
    out_dir = Path(args.outdir)
    configure_sigmod_style()

    for fn, fname in [
        (make_fig_buffer_race, "fig_buffer_race.pdf"),
        (make_fig_mvcc_bandit, "fig_mvcc_bandit.pdf"),
        (make_fig_evoguard_drift, "fig_evoguard_drift.pdf"),
    ]:
        p = out_dir / fname
        fn(summary, p)
        print(f"  ✓ Generated {p} ({p.stat().st_size / 1024.0:.1f} KB)")


if __name__ == "__main__":
    main()
