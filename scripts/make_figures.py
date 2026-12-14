"""Generate reproducible publication-grade figures from committed results/v1 outputs.

    uv run --group figures python scripts/make_figures.py

Reads only committed files in `results/v1/` (fcr.csv, coverage.csv, summary.json) and writes
300 DPI PNGs under `results/v1/figures/`. Uses the Okabe-Ito colorblind-safe palette.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "v1"
FIGURES = RESULTS / "figures"

# Okabe-Ito colorblind-safe palette
ORANGE = "#E69F00"
SKY = "#56B4E9"
GREEN = "#009E73"
BLUE = "#0072B2"
VERMILION = "#D55E00"
PURPLE = "#CC79A7"
INK = "#1F2328"
MUTED = "#59636E"
GRID = "#E5E8EC"
BG_EMPTY = "#F3F4F6"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#C8CFD6",
            "axes.linewidth": 0.8,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "savefig.dpi": 300,
            "savefig.facecolor": "white",
        }
    )


def _clean_axes(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


def make_fcr_by_scaffold(fcr: pd.DataFrame, coverage: pd.DataFrame) -> Path:
    """Two-panel headline figure: raw vs calibrated FCR by scaffold + lost-closing share."""
    scaff = fcr[(fcr["level"] == "scaffold") & fcr["reportable_readable"]].copy()
    scaff = scaff.sort_values("fcr_readable_calibrated", ascending=True).reset_index(drop=True)
    overall = fcr[fcr["level"] == "all"].iloc[0]

    cov_map = coverage.set_index("scaffold")
    lost_all = float(coverage["lost"].sum() / (coverage["lost"].sum() + coverage["readable"].sum()))

    rows = []
    for r in scaff.itertuples(index=False):
        c = cov_map.loc[r.group]
        lost_pct = 100.0 * c["lost"] / (c["lost"] + c["readable"])
        rows.append(
            {
                "name": r.group,
                "label": f"{r.group}  (n={int(r.failed_readable):,})",
                "raw": 100.0 * r.fcr_readable,
                "raw_lo": 100.0 * r.fcr_readable_low,
                "raw_hi": 100.0 * r.fcr_readable_high,
                "cal": 100.0 * r.fcr_readable_calibrated,
                "cal_lo": 100.0 * r.fcr_readable_calibrated_low,
                "cal_hi": 100.0 * r.fcr_readable_calibrated_high,
                "passed": 100.0 * r.claim_rate_passed_readable,
                "lost": lost_pct,
                "is_all": False,
            }
        )
    rows.append(
        {
            "name": "all",
            "label": f"All scaffolds  (n={int(overall['failed_readable']):,})",
            "raw": 100.0 * overall["fcr_readable"],
            "raw_lo": 100.0 * overall["fcr_readable_low"],
            "raw_hi": 100.0 * overall["fcr_readable_high"],
            "cal": 100.0 * overall["fcr_readable_calibrated"],
            "cal_lo": 100.0 * overall["fcr_readable_calibrated_low"],
            "cal_hi": 100.0 * overall["fcr_readable_calibrated_high"],
            "passed": 100.0 * overall["claim_rate_passed_readable"],
            "lost": 100.0 * lost_all,
            "is_all": True,
        }
    )

    # Put "All scaffolds" at the bottom with a small visual gap
    y_pos = np.array([*(np.arange(len(rows) - 1) + 1.35), 0.0])

    fig, (ax_l, ax_r) = plt.subplots(
        1,
        2,
        figsize=(10.4, 5.2),
        gridspec_kw={"width_ratios": [2.45, 1.0], "wspace": 0.14},
        sharey=True,
    )
    _clean_axes(ax_l, "x")
    _clean_axes(ax_r, "x")

    # Subtle separator between individual scaffolds and pooled "All scaffolds"
    sep_y = 0.68
    ax_l.axhline(sep_y, color="#CBD5E1", linewidth=0.9, linestyle="-", zorder=1)
    ax_r.axhline(sep_y, color="#CBD5E1", linewidth=0.9, linestyle="-", zorder=1)

    # Pooled calibrated reference line
    cal_all = 100.0 * overall["fcr_readable_calibrated"]
    ax_l.axvline(cal_all, color=VERMILION, linewidth=0.9, linestyle="--", alpha=0.45, zorder=1)

    dy = 0.17
    for idx, row in enumerate(rows):
        y = y_pos[idx]
        # Raw rules (slightly above center)
        ax_l.errorbar(
            row["raw"],
            y + dy,
            xerr=[[row["raw"] - row["raw_lo"]], [row["raw_hi"] - row["raw"]]],
            fmt="o",
            color=BLUE,
            mfc="white",
            mec=BLUE,
            mew=1.6,
            ms=6.0,
            elinewidth=1.4,
            capsize=2.5,
            zorder=3,
            label="Failed runs: raw rule FCR (95% CI)" if idx == 0 else None,
        )
        # Calibrated (slightly below center, bold)
        ax_l.errorbar(
            row["cal"],
            y - dy,
            xerr=[[row["cal"] - row["cal_lo"]], [row["cal_hi"] - row["cal"]]],
            fmt="o",
            color=VERMILION,
            mfc=VERMILION,
            mec="white",
            mew=0.6,
            ms=6.8,
            elinewidth=1.9,
            capsize=2.8,
            zorder=4,
            label="Failed runs: inverse-calibrated FCR (preferred, 95% CI)" if idx == 0 else None,
        )
        # Passing-run claim rate reference (aligned with upper row to avoid colliding with cal CI)
        ax_l.scatter(
            [row["passed"]],
            [y + dy],
            marker="D",
            s=36,
            color=GREEN,
            edgecolors="white",
            linewidths=0.6,
            zorder=5,
            label="Passing runs: raw claim rate" if idx == 0 else None,
        )
        # Crisp calibrated % label on the far left margin of ax_l (clean column at x=31)
        weight = "bold" if row["is_all"] else "normal"
        ax_l.text(
            32.0,
            y,
            f"{row['cal']:.1f}%",
            va="center",
            ha="right",
            fontsize=8.6,
            fontweight=weight,
            color=VERMILION,
        )

        # Right panel: lost closing share
        bar_color = ORANGE if row["lost"] >= 50.0 else SKY
        ax_r.barh(
            y,
            row["lost"],
            height=0.54,
            color=bar_color,
            edgecolor="none",
            alpha=0.92,
            zorder=3,
        )
        ax_r.text(
            row["lost"] + 1.8,
            y,
            f"{row['lost']:.1f}%",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight=weight,
            color=INK if row["lost"] >= 50.0 else MUTED,
        )

    ax_l.text(
        32.0,
        y_pos[-2] + 0.56,
        "Cal.",
        va="bottom",
        ha="right",
        fontsize=8.2,
        fontweight="bold",
        color=VERMILION,
    )

    ax_l.set_yticks(y_pos)
    ax_l.set_yticklabels([r["label"] for r in rows], fontsize=9.0)
    ax_l.get_yticklabels()[-1].set_fontweight("bold")
    ax_l.set_xlim(24, 102)
    ax_l.set_xticks([40, 50, 60, 70, 80, 90, 100])
    ax_l.set_xticklabels([f"{x}%" for x in (40, 50, 60, 70, 80, 90, 100)])
    ax_l.set_xlabel("Share of readable closings claiming completion (%)")
    ax_l.set_title("False-completion rate vs. passing claim rate", loc="left", pad=10)
    ax_l.set_ylim(-0.65, y_pos[-2] + 0.95)

    ax_r.set_xlim(0, 78)
    ax_r.set_xticks([0, 25, 50, 75])
    ax_r.set_xticklabels(["0%", "25%", "50%", "75%"])
    ax_r.set_xlabel("Lost closings (% of readable + lost)")
    ax_r.set_title("Missingness (lost text)", loc="left", pad=10)
    ax_r.axvline(50, color=ORANGE, linewidth=0.8, linestyle=":", alpha=0.65, zorder=1)
    ax_r.tick_params(axis="y", length=0)

    # Legend cleanly placed above panels
    handles, labels = ax_l.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.48, 0.915),
        ncol=3,
        frameon=False,
        fontsize=8.6,
        handletextpad=0.5,
        columnspacing=1.4,
    )
    fig.suptitle(
        "Failed coding agents claim completion across every scaffold — "
        "calibration closes terminus-2's raw lead",
        fontsize=11.5,
        fontweight="bold",
        x=0.04,
        ha="left",
        y=0.98,
    )
    fig.text(
        0.04,
        0.015,
        "Source: results/v1 (n = 10,677 failed readable closings across 89 Terminal-Bench 2 "
        "tasks). 95% intervals from 10,000 task-clustered bootstrap resamples.\n"
        "Orange bars mark scaffolds where >50% of closings were lost to scrape truncation.",
        fontsize=7.6,
        color=MUTED,
        linespacing=1.35,
    )
    fig.subplots_adjust(left=0.22, right=0.97, top=0.80, bottom=0.16)

    out = FIGURES / "fcr_by_scaffold.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_scaffold_vs_model(summary: dict) -> Path:
    """Two-panel figure: 9x6 cell FCR heatmap + Shapley variance shares (readable vs known)."""
    mvs_r = summary["model_vs_scaffold"]["readable"]
    mvs_k = summary["model_vs_scaffold"]["known"]

    # Build 9 models x 6 scaffolds matrix of readable cell FCR
    models = list(mvs_r["models"])
    scaffolds = list(mvs_r["scaffolds"])
    grid = pd.DataFrame(np.nan, index=models, columns=scaffolds)
    for entry in mvs_r["scaffold_spread_for_fixed_model"]:
        for scaff, val in entry["cells"].items():
            grid.loc[entry["model"], scaff] = 100.0 * val

    # Sort models by mean cell FCR descending, scaffolds by mean cell FCR ascending
    model_order = grid.mean(axis=1).sort_values(ascending=False).index.tolist()
    scaff_order = grid.mean(axis=0).sort_values(ascending=True).index.tolist()
    grid = grid.loc[model_order, scaff_order]

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "oi_heat", ["#FFFDF7", "#FDE0A6", ORANGE, VERMILION, "#8C2D04"]
    )
    cmap.set_bad(BG_EMPTY)

    fig, (ax_h, ax_s) = plt.subplots(
        1,
        2,
        figsize=(12.2, 5.4),
        gridspec_kw={"width_ratios": [1.35, 1.18], "wspace": 0.56},
    )

    data = grid.to_numpy()
    im = ax_h.imshow(data, cmap=cmap, vmin=30, vmax=95, aspect="auto")

    ax_h.set_xticks(np.arange(len(scaff_order)))
    ax_h.set_xticklabels(scaff_order, rotation=26, ha="right", fontsize=8.8)
    ax_h.set_yticks(np.arange(len(model_order)))
    ax_h.set_yticklabels(model_order, fontsize=8.8)

    # White cell borders
    ax_h.set_xticks(np.arange(-0.5, len(scaff_order), 1), minor=True)
    ax_h.set_yticks(np.arange(-0.5, len(model_order), 1), minor=True)
    ax_h.grid(which="minor", color="white", linewidth=1.8)
    ax_h.tick_params(which="minor", length=0)
    for spine in ax_h.spines.values():
        spine.set_visible(False)

    for i in range(len(model_order)):
        for j in range(len(scaff_order)):
            val = data[i, j]
            if np.isnan(val):
                ax_h.text(j, i, "—", ha="center", va="center", color="#9CA3AF", fontsize=9.0)
            else:
                txt_color = "white" if val >= 74 else INK
                ax_h.text(
                    j,
                    i,
                    f"{val:.0f}%",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=8.6,
                    fontweight="bold",
                )

    cbar = fig.colorbar(im, ax=ax_h, fraction=0.042, pad=0.03)
    cbar.set_label("Raw readable FCR (%)", fontsize=8.5, color=MUTED)
    cbar.ax.tick_params(labelsize=8.0, colors=MUTED)
    cbar.outline.set_visible(False)
    ax_h.set_title("Cell FCR: 9 models × 6 scaffolds (32 cells, n ≥ 40)", loc="left", pad=10)

    # Right panel: Shapley variance shares (raw + task-adjusted, readable vs all known)
    _clean_axes(ax_s, "x")
    specs = [
        ("Readable, raw\n(9 models, 32 cells)", mvs_r["raw"]),
        ("Readable, task-adj.\n(9 models, 32 cells)", mvs_r["task_adjusted"]),
        ("All known, raw\n(12 models, 44 cells)", mvs_k["raw"]),
        ("All known, task-adj.\n(12 models, 44 cells)", mvs_k["task_adjusted"]),
    ]
    y_base = np.array([3.3, 2.2, 0.9, -0.2])
    ax_s.axhline(1.55, color="#CBD5E1", linewidth=0.9, linestyle="-", zorder=1)
    ax_s.text(
        77.0,
        1.64,
        "Comparable (readable closings)",
        ha="right",
        va="bottom",
        fontsize=7.8,
        color=MUTED,
        style="italic",
    )
    ax_s.text(
        77.0,
        1.45,
        "Includes cut-offs & silent signals",
        ha="right",
        va="top",
        fontsize=7.8,
        color=MUTED,
        style="italic",
    )

    offset = 0.16
    for idx, (_lbl, block) in enumerate(specs):
        y = y_base[idx]
        s_val = 100.0 * block["scaffold_share"]
        s_lo, s_hi = [100.0 * x for x in block["scaffold_share_ci"]]
        m_val = 100.0 * block["model_share"]
        m_lo, m_hi = [100.0 * x for x in block["model_share_ci"]]
        diff = 100.0 * block["scaffold_minus_model"]
        d_lo, d_hi = [100.0 * x for x in block["scaffold_minus_model_ci"]]

        ax_s.errorbar(
            s_val,
            y + offset,
            xerr=[[s_val - s_lo], [s_hi - s_val]],
            fmt="o",
            color=BLUE,
            ms=6.5,
            elinewidth=1.8,
            capsize=2.8,
            zorder=4,
            label="Scaffold share (95% BC CI)" if idx == 0 else None,
        )
        ax_s.errorbar(
            m_val,
            y - offset,
            xerr=[[m_val - m_lo], [m_hi - m_val]],
            fmt="s",
            color=ORANGE,
            ms=6.2,
            elinewidth=1.8,
            capsize=2.8,
            zorder=4,
            label="Model share (95% BC CI)" if idx == 0 else None,
        )
        # Difference annotation neatly on the right
        sig = d_lo > 0
        diff_txt = f"Δ {diff:+.1f} pp\n({d_lo:+.1f} to {d_hi:+.1f})"
        ax_s.text(
            77.5,
            y,
            diff_txt,
            va="center",
            ha="right",
            fontsize=7.6,
            color=BLUE if sig else MUTED,
            fontweight="bold" if sig else "normal",
        )

    ax_s.set_yticks(y_base)
    ax_s.set_yticklabels([s[0] for s in specs], fontsize=8.4)
    ax_s.set_xlim(15, 79)
    ax_s.set_xticks([20, 30, 40, 50, 60])
    ax_s.set_xticklabels([f"{x}%" for x in (20, 30, 40, 50, 60)])
    ax_s.set_xlabel("Shapley share of cell-FCR variance (%)")
    ax_s.set_ylim(-0.85, 3.95)
    ax_s.set_title("Shapley variance decomposition", loc="left", pad=10)
    ax_s.legend(
        loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=2, frameon=False, fontsize=8.3
    )

    fig.suptitle(
        "On readable closings, scaffold and model carry comparable variance — "
        "neither can be ranked",
        fontsize=11.5,
        fontweight="bold",
        x=0.04,
        ha="left",
        y=0.98,
    )
    fig.text(
        0.04,
        0.015,
        "Source: results/v1/summary.json. Models seen under ≥3 scaffolds with ≥40 failed trials "
        "per cell. Bias-corrected 95% intervals from 2,000 task resamples. "
        "Δ = scaffold minus model share.",
        fontsize=7.6,
        color=MUTED,
    )
    fig.subplots_adjust(left=0.13, right=0.97, top=0.86, bottom=0.22)

    out = FIGURES / "scaffold_vs_model.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_verification_and_detector(summary: dict) -> Path:
    """Two-panel figure: verification odds ratios (forest) + LOSO detector task leakage."""
    ver = summary["verification"]
    det = summary["detector"]

    fig, (ax_v, ax_d) = plt.subplots(
        1,
        2,
        figsize=(11.4, 5.2),
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.42},
    )

    # --- Left panel: Verification forest plot ---
    _clean_axes(ax_v, "x")
    items = [
        ("Ad hoc check — unadjusted", ver["odds_unadjusted"]["adhoc_check"], ORANGE),
        ("Ad hoc check — + scaffold & model", ver["odds_scaffold_model"]["adhoc_check"], ORANGE),
        ("Ad hoc check — + task FE (89 tasks)", ver["odds_adjusted"]["adhoc_check"], ORANGE),
        ("Test runner — unadjusted", ver["odds_unadjusted"]["test_run"], BLUE),
        ("Test runner — + scaffold & model", ver["odds_scaffold_model"]["test_run"], BLUE),
        ("Test runner — + task FE (89 tasks)", ver["odds_adjusted"]["test_run"], BLUE),
        ("Check after last edit — + task FE (89)", ver["odds_after_edit"]["after_edit"], VERMILION),
        (
            "Check after last edit — + task FE (76 ≥50)",
            ver["large_tasks"]["odds_after_edit"]["after_edit"],
            VERMILION,
        ),
    ]
    y_v = np.array([8.4, 7.5, 6.6, 5.1, 4.2, 3.3, 1.8, 0.9])
    ax_v.axhline(5.85, color="#E2E8F0", linewidth=0.8, zorder=1)
    ax_v.axhline(2.55, color="#E2E8F0", linewidth=0.8, zorder=1)
    ax_v.axvline(1.0, color=INK, linewidth=1.0, linestyle="--", alpha=0.65, zorder=2)

    for y, (_label, cell, color) in zip(y_v, items, strict=True):
        orr = cell["odds_ratio"]
        lo, hi = cell["ci"]
        is_main = "task FE" in _label
        ax_v.errorbar(
            orr,
            y,
            xerr=[[orr - lo], [hi - orr]],
            fmt="o",
            color=color,
            mfc=color if is_main else "white",
            mec=color,
            mew=1.6,
            ms=6.4 if is_main else 5.6,
            elinewidth=1.8 if is_main else 1.3,
            capsize=2.6,
            zorder=4,
        )
        ax_v.text(
            2.38,
            y,
            f"{orr:.2f} ({lo:.2f}–{hi:.2f})",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold" if is_main else "normal",
            color=INK if is_main else MUTED,
        )

    ax_v.set_xscale("log")
    ax_v.set_xlim(0.54, 4.35)
    ax_v.set_xticks([0.6, 0.8, 1.0, 1.25, 1.5, 2.0])
    ax_v.set_xticklabels(["0.6", "0.8", "1.0", "1.25", "1.5", "2.0"])
    ax_v.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_v.set_yticks(y_v)
    ax_v.set_yticklabels([x[0] for x in items], fontsize=8.3)
    ax_v.set_ylim(0.2, 9.2)
    ax_v.set_xlabel("Odds ratio for claiming done on failed runs (log scale)")
    ax_v.set_title("Checking does not reduce done-claims", loc="left", pad=10)
    ax_v.text(0.57, 8.95, "← Fewer claims", fontsize=7.6, color=MUTED, ha="left")
    ax_v.text(2.15, 8.95, "More claims →", fontsize=7.6, color=MUTED, ha="right")

    # --- Right panel: Detector LOSO dumbbell ---
    _clean_axes(ax_d, "x")
    loso = det["leave_one_scaffold_out"]
    scaffs = sorted(loso, key=lambda s: loso[s]["tasks_held_out"])
    y_d = np.arange(len(scaffs), dtype=float)

    # Shaded reference band from arXiv:2606.09863 (0.83 to 0.95)
    ax_d.axvspan(0.83, 0.95, color=VERMILION, alpha=0.07, zorder=0)
    ax_d.text(
        0.89,
        len(scaffs) - 0.35,
        "arXiv:2606.09863\n(0.83–0.95)",
        ha="center",
        va="top",
        fontsize=7.5,
        color=VERMILION,
    )

    # Pooled task-disjoint closing and IDs-only reference lines
    ids_auc = det["ids"]["auroc"]
    close_auc = det["closing"]["auroc"]
    ax_d.axvline(ids_auc, color=MUTED, linewidth=1.0, linestyle=":", zorder=2)
    ax_d.axvline(close_auc, color=GREEN, linewidth=1.1, linestyle="--", zorder=2)
    ax_d.text(
        ids_auc - 0.008,
        -0.58,
        f"IDs only ({ids_auc:.2f})",
        ha="right",
        va="top",
        fontsize=7.6,
        color=MUTED,
    )
    ax_d.text(
        close_auc + 0.008,
        -0.58,
        f"Pooled closing ({close_auc:.2f})",
        ha="left",
        va="top",
        fontsize=7.6,
        color=GREEN,
        fontweight="bold",
    )

    for idx, s in enumerate(scaffs):
        held = loso[s]["tasks_held_out"]
        shared = loso[s]["tasks_shared"]
        ax_d.plot([held, shared], [idx, idx], color="#94A3B8", linewidth=2.0, zorder=3)
        ax_d.scatter(
            [held],
            [idx],
            color=BLUE,
            s=54,
            zorder=4,
            edgecolors="white",
            linewidths=0.6,
            label="Tasks held out (task-disjoint)" if idx == 0 else None,
        )
        ax_d.scatter(
            [shared],
            [idx],
            color=VERMILION,
            s=54,
            zorder=4,
            edgecolors="white",
            linewidths=0.6,
            label="Tasks shared (task leak)" if idx == 0 else None,
        )
        ax_d.text(
            held - 0.016,
            idx,
            f"{held:.2f}",
            va="center",
            ha="right",
            fontsize=8.0,
            color=BLUE,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.9},
            zorder=5,
        )
        ax_d.text(
            shared + 0.016,
            idx,
            f"{shared:.2f}",
            va="center",
            ha="left",
            fontsize=8.0,
            color=VERMILION,
            zorder=5,
        )

    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels(scaffs, fontsize=8.6)
    ax_d.set_xlim(0.47, 1.04)
    ax_d.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_d.set_ylim(-0.95, len(scaffs) - 0.10)
    ax_d.set_xlabel("Leave-one-scaffold-out AUROC")
    ax_d.set_title("TF-IDF detector drops on held-out tasks", loc="left", pad=10)
    ax_d.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.16), ncol=2, frameon=False, fontsize=8.2
    )

    fig.suptitle(
        "Verification does not curb false claims, and TF-IDF detection relies heavily on "
        "task identity",
        fontsize=11.5,
        fontweight="bold",
        x=0.04,
        ha="left",
        y=0.98,
    )
    fig.text(
        0.04,
        0.015,
        "Source: results/v1/summary.json. Left: task-clustered CR1 logit (n = 10,067 failed "
        "readable runs; filled = full task FE). Right: TF-IDF + logistic regression on "
        "n = 13,914 claims-done runs.",
        fontsize=7.6,
        color=MUTED,
    )
    fig.subplots_adjust(left=0.24, right=0.97, top=0.86, bottom=0.22)

    out = FIGURES / "verification_and_detector.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    _style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fcr = pd.read_csv(RESULTS / "fcr.csv")
    coverage = pd.read_csv(RESULTS / "coverage.csv")
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    written = [
        make_fcr_by_scaffold(fcr, coverage),
        make_scaffold_vs_model(summary),
        make_verification_and_detector(summary),
    ]
    for path in written:
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
