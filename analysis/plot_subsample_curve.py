"""
Plot subsample_curve.json: delta RAG+TTT - RAG vs N (log scale) per metrik.
Filled marker = significant (95% CI excludes 0), hollow = not significant.
Saved as subsample_curve.png (DPI 200).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

IN = Path("subsample_curve.json")
OUT = Path("subsample_curve.png")

METRICS = ["bleu1", "meteor", "cider", "rouge_l", "bertscore_f1"]
TITLES = {
    "bleu1": "BLEU-1",
    "meteor": "METEOR",
    "cider": "CIDEr",
    "rouge_l": "ROUGE-L",
    "bertscore_f1": "BERTScore-F1",
}


def main():
    payload = json.loads(IN.read_text())
    curve = payload["subsample_curve"]
    ns = [row["n"] for row in curve]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True)
    axes = axes.flatten()

    for ax_i, m in enumerate(METRICS):
        ax = axes[ax_i]
        deltas = [row["roco_rag_ttt_minus_rag"][m]["delta"] for row in curve]
        los = [row["roco_rag_ttt_minus_rag"][m]["ci_lo"] for row in curve]
        his = [row["roco_rag_ttt_minus_rag"][m]["ci_hi"] for row in curve]
        sigs = [row["roco_rag_ttt_minus_rag"][m]["sig"] for row in curve]

        err_lo = [d - lo for d, lo in zip(deltas, los)]
        err_hi = [hi - d for d, hi in zip(deltas, his)]

        ax.axhline(0.0, color="gray", lw=0.8, ls="--", alpha=0.7)
        ax.errorbar(ns, deltas, yerr=[err_lo, err_hi],
                    fmt="none", ecolor="#888", elinewidth=1.0,
                    capsize=3, alpha=0.8, zorder=2)
        ax.plot(ns, deltas, color="#3a3a3a", lw=1.0, zorder=3)

        for n, d, sig in zip(ns, deltas, sigs):
            if sig:
                ax.scatter([n], [d], s=70, c="#d62728",
                           edgecolors="#d62728", linewidths=1.5, zorder=4)
            else:
                ax.scatter([n], [d], s=70, facecolors="white",
                           edgecolors="#1f77b4", linewidths=1.5, zorder=4)

        ax.set_xscale("log")
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns], rotation=0, fontsize=8)
        ax.set_title(TITLES[m], fontsize=11)
        ax.set_ylabel(r"$\Delta$ (RAG+TTT $-$ RAG)", fontsize=9)
        if ax_i >= 3:
            ax.set_xlabel("N (subsample size, log scale)", fontsize=9)
        ax.grid(True, which="both", alpha=0.25)

    legend_ax = axes[-1]
    legend_ax.axis("off")
    legend_ax.scatter([], [], s=70, c="#d62728", label="significant (p<0.05)")
    legend_ax.scatter([], [], s=70, facecolors="white",
                      edgecolors="#1f77b4", linewidths=1.5,
                      label="not significant")
    legend_ax.errorbar([], [], yerr=[[0], [0]], fmt="none",
                       ecolor="#888", capsize=3, label="95% bootstrap CI")
    legend_ax.legend(loc="center", fontsize=11, frameon=False)
    legend_ax.text(0.5, 0.05,
                   "ROCO subsample curve\nB=2000, seed=42",
                   ha="center", va="bottom",
                   transform=legend_ax.transAxes, fontsize=9, color="#555")

    fig.suptitle(
        "ROCO subsample curve: how the RAG+TTT $-$ RAG gap evolves with N",
        fontsize=13, y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print(f"[write] {OUT}")


if __name__ == "__main__":
    main()
