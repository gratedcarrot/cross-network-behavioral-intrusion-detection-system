#!/usr/bin/env python3
"""Regenerate all three manuscript figures from archived evidence.

Requires matplotlib. No network, raw dataset, or trained model is used.
Outputs PNG, PDF, SVG and the exact chart values under generated/figures.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from reproduce_results import compute_rows, load_evidence, write_csv

CASES = [("iot-sfc", "IoT-SFC"), ("ctu-sme11", "CTU-SME-11"),
         ("ctu-idseval6", "CTU-IDSEVAL-6"), ("ton-iot", "ToN-IoT"),
         ("mirai34", "Mirai-34"), ("hideandseek", "Hide-and-Seek")]


def configure_fonts():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = "Liberation Serif" if "Liberation Serif" in installed else "DejaVu Serif"
    plt.rcParams.update({"font.family": family, "font.size": 8,
                         "axes.labelsize": 8, "axes.titlesize": 8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.fonttype": "none"})


def save(fig, output, name, title):
    for extension in ("png", "pdf", "svg"):
        metadata = {"Title": title}
        if extension == "pdf":
            metadata["Author"] = "Aryan Paode"
        fig.savefig(output / f"{name}.{extension}", dpi=400, metadata=metadata)
    plt.close(fig)


def pipeline(output):
    fig, ax = plt.subplots(figsize=(3.495, 3.2))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 3.5), ylim=(0, 3.2))
    ax.axis("off")
    ink, accent, fill = "#202c2f", "#286963", "#eff5f4"

    def box(x, y, w, h, text, face="white", weight="normal"):
        patch = FancyBboxPatch((x-w/2, y-h/2), w, h,
                              boxstyle="round,pad=0.006,rounding_size=0.025",
                              linewidth=.75, edgecolor=ink, facecolor=face)
        ax.add_patch(patch)
        ax.text(x, y, text, ha="center", va="center", fontsize=8,
                color=ink, weight=weight, linespacing=1.15)
        return x, y, w, h

    def arrow(start, end, dashed=False, color=ink):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7,
                                    linewidth=.8, color=color,
                                    linestyle=(0, (3, 2)) if dashed else "solid",
                                    shrinkA=0, shrinkB=0, zorder=3))

    box(1.75, 2.93, 3.28, .42,
        "SOURCE FITTING: IoT-23 + CIC-IDS2017\nLearned weights and source-calibrated thresholds", face=fill)
    x, w = 1.32, 2.40
    records = box(x, 2.45, w, .34, "Canonical target Zeek records\nStable chronological replay")
    features = box(x, 1.96, w, .42, "37 behavioral / flow features\n300 s history + 45/900 s EMAs", face=fill)
    heads = box(x, 1.49, w, .34, "Frozen scan / credential / other\nScores + structural gates")
    episodes = box(x, 1.06, w, .28, "Direct OR + 120 s episodes")
    guard = box(x, .62, w, .50,
                "TCP/S0 support: any one path\n≥2 hosts/300 s; ≥8 events/1 s;\n≥5 same host-port attempts/300 s", face=fill)
    alerts = box(x, .23, w, .20, "Final alerts", weight="bold")
    for upper, lower in zip((records, features, heads, episodes, guard),
                            (features, heads, episodes, guard, alerts)):
        arrow((x, upper[1]-upper[3]/2-.008), (x, lower[1]+lower[3]/2+.008))
    ax.plot([2.66, 2.66], [2.714, 1.49], color=accent, linewidth=.8, linestyle=(0, (3, 2)))
    arrow((2.66, 1.49), (2.535, 1.49), dashed=True, color=accent)
    ax.text(2.685, 1.91, "fixed", color=accent, rotation=90, ha="left", va="center", fontsize=8)
    box(3.08, 2.45, .65, .40, "Target\nlabels")
    box(3.08, .23, .65, .20, "Metrics", weight="bold")
    arrow((3.08, 2.24), (3.08, .342))
    arrow((2.535, .23), (2.745, .23))
    ax.text(3.14, 1.2, "evaluation only", rotation=90, ha="left", va="center", fontsize=8, color=ink)
    ax.text(1.75, .01, "Unlabeled runtime state updates; learned model stays fixed.",
            ha="center", va="bottom", fontsize=8, color=ink)
    save(fig, output, "pipeline", "Frozen Zeek Hybrid Detector pipeline")


def performance(rows, output):
    lookup = {(r["case"], r["model"]): r for r in rows if r["configuration"] == "native_zeek"}
    cases = [item for item in CASES if (item[0], "A") in lookup]
    values = []
    for case, label in cases:
        for model in ("A", "D"):
            row = lookup[(case, model)]
            values.append({"case": case, "display_name": label, "model": model,
                           **{k: row[k] for k in ("TP", "FN", "FP", "TN")},
                           "recall_pct": 100*row["recall"], "fpr_pct": 100*row["fpr"],
                           "source_file": row["source_file"], "json_pointer": row["json_pointer"]})
    write_csv(output / "performance_gains_values.csv", values)
    fig, axes = plt.subplots(1, 2, figsize=(7.24, 2.3), sharey=True)
    fig.subplots_adjust(left=.165, right=.98, bottom=.29, top=.72, wspace=.15)
    colors = {"A": "#333333", "D": "#196B70"}
    for ax, metric, title, limits, ticks in zip(
        axes, ("recall_pct", "fpr_pct"), ("(a) Recall (%)", "(b) False-positive rate (%)"),
        ((0, 100), (0, 11)), ((0, 25, 50, 75, 100), (0, 2, 4, 6, 8, 10))):
        for i, (case, _) in enumerate(cases):
            y = len(cases)-1-i
            pair = {r["model"]: r[metric] for r in values if r["case"] == case}
            ax.plot([pair["A"], pair["D"]], [y, y], color=".62", lw=1.35, zorder=2)
            ax.scatter([pair["A"]], [y], s=38, marker="o", facecolor="white",
                       edgecolor=colors["A"], linewidth=1.1, zorder=4, clip_on=False)
            ax.scatter([pair["D"]], [y], s=27, marker="s", facecolor=colors["D"],
                       edgecolor=colors["D"], linewidth=.75, zorder=5, clip_on=False)
        ax.set_xlim(*limits); ax.set_xticks(ticks); ax.set_ylim(-.45, 3.45)
        ax.set_yticks([3, 2, 1, 0]); ax.set_yticklabels([label for _, label in cases])
        ax.grid(axis="x", color=".90", lw=.65, zorder=0)
        ax.tick_params(axis="y", length=0, pad=6); ax.tick_params(axis="x", length=3, pad=3)
        ax.set_title(title, loc="left", fontsize=9, pad=8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(".45"); ax.spines["bottom"].set_linewidth(.6)
    axes[1].tick_params(axis="y", labelleft=False)
    legend = [Line2D([], [], color="none", marker="o", markerfacecolor="white",
                     markeredgecolor=colors["A"], markeredgewidth=1.1, markersize=5.5,
                     label="A: IoT-only stateless"),
              Line2D([], [], color="none", marker="s", markerfacecolor=colors["D"],
                     markeredgecolor=colors["D"], markersize=5, label="D: Dual-source hybrid")]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.56, 1.0), ncol=2,
               frameon=False, fontsize=8.5, handletextpad=.55, columnspacing=2)
    fig.text(.165, .04, "All eligible labeled records; no protocol filtering.", fontsize=8, color=".25")
    save(fig, output, "performance_gains", "Original baseline and frozen hybrid cross-network performance")


def ablation(rows, output):
    lookup = {(r["case"], r["model"]): r for r in rows if r["role"].startswith("main_")}
    values = []
    for case, label in CASES:
        c, d = lookup[(case, "C")], lookup[(case, "D")]
        values.append({"case": case, "label": label,
                       "specificity_gain_pp": 100*(c["fpr"]-d["fpr"]),
                       "recall_change_pp": 100*(d["recall"]-c["recall"]),
                       "balanced_accuracy_change_pp": 100*(d["balanced_accuracy"]-c["balanced_accuracy"])})
    write_csv(output / "source_ablation_values.csv", values)
    fig, axes = plt.subplots(1, 2, figsize=(7.24, 1.30), sharey=True)
    fig.subplots_adjust(left=.145, right=.995, bottom=.20, top=.86, wspace=.21)
    y = list(range(len(values)))
    for ax, field, title, limits, ticks in (
        (axes[0], "specificity_gain_pp", "(a) Specificity gain (pp)", (-1.15, 12.4), [0, 4, 8, 12]),
        (axes[1], "recall_change_pp", "(b) Recall change (pp)", (-10.7, 1.8), [-10, -8, -6, -4, -2, 0])):
        data = [r[field] for r in values]
        ax.axvline(0, color="#545454", lw=.7, zorder=1)
        ax.hlines(y, [min(v, 0) for v in data], [max(v, 0) for v in data], color="#b5b5b5", lw=1.7, zorder=2)
        ax.scatter(data, y, c=["#1c6b70" if v >= 0 else "#a74732" for v in data], s=18, zorder=3, marker="s")
        for yy, value in zip(y, data):
            ax.annotate(f"{value:+.3f}" if value else "0.000", (value, yy), xytext=(4, 0),
                        textcoords="offset points", va="center", ha="left", fontsize=8,
                        color="#151515", bbox={"facecolor": "white", "edgecolor": "none", "pad": .25})
        ax.set_xlim(*limits); ax.set_xticks(ticks); ax.set_ylim(5.55, -.55)
        ax.set_yticks(y); ax.set_yticklabels([r["label"] for r in values]); ax.set_title(title, pad=3)
        ax.tick_params(axis="x", length=2, width=.5, pad=2); ax.tick_params(axis="y", length=0, pad=3)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#777777"); ax.spines["bottom"].set_linewidth(.5)
    save(fig, output, "source_ablation", "Source addition changes specificity and recall across six cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    root = args.repo_root.resolve()
    output = args.output_dir.resolve() if args.output_dir else root / "generated/figures"
    output.mkdir(parents=True, exist_ok=True)
    manifest, documents = load_evidence(root)
    rows = compute_rows(manifest, documents)
    configure_fonts()
    pipeline(output); ablation(rows, output); performance(rows, output)
    print(f"Regenerated all three manuscript figures and chart values in {output}")


if __name__ == "__main__":
    main()
