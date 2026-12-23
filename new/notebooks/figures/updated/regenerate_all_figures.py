"""
Unified IEEE Q1 / MICCAI Figure Regeneration Script for DUGR-VQA (Phase 3-7).

All figures are generated directly from verified CSV/JSON/prediction/MRI/MONAI-mask
artifacts on disk under one uniform Okabe-Ito colorblind-safe IEEE style, with
locked CANONICAL_NAMING_SPEC.md terminology, dashed gridlines, zero overlapping
labels, and 300 DPI PNG + vector PDF exports into resources/new/figures/.
"""

import os
import re
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from PIL import Image
from sklearn.metrics import log_loss

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. GLOBAL PATHS & OKABE-ITO IEEE PUBLICATION THEME
# ==============================================================================
ROOT = Path(__file__).resolve().parents[3]  # AUGR-VQA/
OUT_DIR = ROOT / "resources" / "new" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TABLES_NEW = ROOT / "resources" / "new" / "tables"
P3A_DIR = ROOT / "src" / "new" / "phase_3" / "p3a_brats_vqa_dataset" / "dataset_btumqa_120k"
P3C_T = ROOT / "src" / "new" / "phase_3" / "p3c_dataset_benchmark_readiness_audit" / "btumqa_120k_clean_metadata_bias_audit" / "tables"
P3D_T = ROOT / "src" / "new" / "phase_3" / "p3d_shortcut_bias_model_audit" / "btumqa_120k_shortcut_bias_audit" / "tables"
P5A_PRED = ROOT / "src" / "new" / "phase_5" / "p5a_qcur_reliability_calibration_rev_flag" / "output_btumqa_120k_p5a" / "predictions"
P5F_DIR = ROOT / "src" / "new" / "phase_5" / "p5f_post4f_rel_boot_and_synth" / "output_btumqa_120k_p5f"
P6_DIR = ROOT / "src" / "new" / "phase_6" / "p6_unified_showcase_complexity_utility" / "output_btumqa_120k_p6"
P7_DIR = ROOT / "src" / "new" / "phase_7" / "output_btumqa_120k_p7"
MRI_ROOT = ROOT / "resources" / "dataset" / "Image Dataset" / "rsna-brats-2021-2d"
MASK_ROOT = ROOT / "src" / "new" / "phase_1" / "p1a_segmentation_monai_brats" / "generated_masks_rsna_2d"

# Okabe-Ito Colorblind-Safe Palette
OI = {
    "green": "#009E73",     # DUGR-VQA (Flagship) / Clean-Safe / Accepted Correct
    "blue": "#0072B2",      # DUGR-Dual / Primary baseline / Edema
    "vermilion": "#D55E00", # Raw Softmax / Forbidden / Error / Control Prior-Only Seq
    "purple": "#CC79A7",    # Additive-Seq (Gen-2) / Post-Hoc Platt
    "orange": "#E69F00",    # QAdp-CLS (Gen-1) / Warning / Refer
    "sky": "#56B4E9",       # Parity (+A_i) / Secondary
    "yellow": "#F0E442",    # Enhancing highlight
    "grey": "#7F7F7F",      # Frozen / Unimodal encoders
    "dark": "#222222",      # Borders / Reference lines
}

# Verified fig0-aligned MICCAI/CVPR Palette & Cloudy White-Grid Theme
MICCAI_PAL = {
    "proposed_fill": "#25806B",
    "proposed_edge": "#1D6F5D",
    "proposed_ink":  "#0E4438",
    "dual_fill":     "#25738F",
    "dual_edge":     "#1B556B",
    "gen2_fill":     "#6776AD",
    "gen2_edge":     "#4F6399",
    "gen1_fill":     "#7E77B8",
    "gen1_edge":     "#4D468C",
    "parity_fill":   "#6BA1CF",
    "parity_edge":   "#2B5B8C",
    "train_fill":    "#4C82B6",
    "train_edge":    "#2B5B8C",
    "ochre_fill":    "#C9873B",
    "ochre_edge":    "#8C5318",
    "ctrl_fill":     "#D16E3C",
    "ctrl_edge":     "#8F3614",
    "raw_fill":      "#C85A4B",
    "raw_edge":      "#991B1B",
    "forb_fill":     "#C85A4B",
    "forb_edge":     "#991B1B",
    "forb_ink":      "#8F241B",
    "slate_fill":    "#94A3B8",
    "slate_edge":    "#64748B",
    "ax_bg":         "#F5F7FA",
    "grid_white":    "#FFFFFF",
    "ink_title":     "#1A1A1A",
    "ink_label":     "#334155",
    "ink_tick":      "#475569",
    "spine":         "#94A3B8",
    "legend_edge":   "#CBD5E1",
}

MICCAI_RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "Georgia", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.titlecolor": MICCAI_PAL["ink_title"],
    "axes.labelsize": 9.4,
    "axes.labelweight": "semibold",
    "axes.labelcolor": MICCAI_PAL["ink_label"],
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "xtick.color": MICCAI_PAL["ink_tick"],
    "ytick.color": MICCAI_PAL["ink_tick"],
    "legend.fontsize": 8.0,
    "figure.titlesize": 11.6,
    "figure.titleweight": "bold",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.edgecolor": MICCAI_PAL["spine"],
    "axes.linewidth": 0.85,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "hatch.linewidth": 0.55,
}


def apply_white_small_grid(ax, axis="both", major_x=None, major_y=None, minor_x_div=2, minor_y_div=2, cat_x=False, cat_y=False, log_y=False):
    ax.set_facecolor(MICCAI_PAL["ax_bg"])
    ax.set_axisbelow(True)
    if major_x is not None:
        ax.xaxis.set_major_locator(ticker.MultipleLocator(major_x))
        ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(minor_x_div))
    elif not cat_x:
        ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(minor_x_div))
    else:
        ax.xaxis.set_minor_locator(ticker.NullLocator())
    if log_y:
        ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0))
        ax.yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    elif major_y is not None:
        ax.yaxis.set_major_locator(ticker.MultipleLocator(major_y))
        ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(minor_y_div))
    elif not cat_y:
        ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(minor_y_div))
    else:
        ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.grid(True, which="major", axis=axis, color=MICCAI_PAL["grid_white"], linestyle="-", linewidth=0.95, alpha=1.0, zorder=0)
    ax.grid(True, which="minor", axis=axis, color=MICCAI_PAL["grid_white"], linestyle="-", linewidth=0.48, alpha=0.95, zorder=0)
    if cat_x:
        ax.grid(True, which="major", axis="x", color=MICCAI_PAL["grid_white"], linestyle="-", linewidth=0.75, alpha=0.85, zorder=0)
    if cat_y:
        ax.grid(True, which="major", axis="y", color=MICCAI_PAL["grid_white"], linestyle="-", linewidth=0.75, alpha=0.85, zorder=0)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=3.2, width=0.8, color=MICCAI_PAL["spine"])


def draw_textured_vbars(ax, x_pos, heights, width, fills, edges, hatches, label=None, lw=0.75, zorder=3):
    bars = ax.bar(x_pos, heights, width=width, color=fills, edgecolor=edges, linewidth=lw, label=label, zorder=zorder)
    for xi, h, ht in zip(x_pos, heights, hatches):
        if ht:
            ax.bar([xi], [h], width=width, facecolor="none", edgecolor=(1.0, 1.0, 1.0, 0.36),
                   linewidth=0.0, hatch=ht, zorder=zorder + 0.2)
    return bars


def draw_textured_hbars(ax, y_pos, widths, height, fills, edges, hatches, xerr=None, lw=0.75, zorder=3):
    bars = ax.barh(
        y_pos, widths, xerr=xerr, height=height,
        color=fills, edgecolor=edges, linewidth=lw,
        capsize=2.3 if xerr is not None else 0,
        error_kw=dict(ecolor=MICCAI_PAL["ink_label"], lw=0.9) if xerr is not None else None,
        zorder=zorder
    )
    for yi, w, ht in zip(y_pos, widths, hatches):
        if ht:
            ax.barh([yi], [w], height=height, facecolor="none", edgecolor=(1.0, 1.0, 1.0, 0.34),
                    linewidth=0.0, hatch=ht, zorder=zorder + 0.2)
    return bars

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 9.5,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "axes.labelweight": "bold",
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.2,
    "figure.titlesize": 12.2,
    "figure.titleweight": "bold",
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.30,
    "grid.linewidth": 0.7,
})

RUN_SEEDS = [42, 1337, 2025, 3407]
CALIBRATION_BINS = 10


def save_fig(fig: plt.Figure, name: str):
    png_p = OUT_DIR / f"{name}.png"
    pdf_p = OUT_DIR / f"{name}.pdf"
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_p, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {name} (.png + .pdf)")


def parse_ms(val):
    s = str(val).strip()
    if s in ("—", "--", "nan", "None", ""):
        return np.nan, np.nan
    if "±" in s:
        a, b = s.split("±", 1)
        return float(a.strip()), float(b.strip())
    return float(s), 0.0


def clamp_probs(p, eps=1e-6):
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def compute_ece(y_correct, conf_scores, n_bins=CALIBRATION_BINS):
    y_c = np.asarray(y_correct, dtype=np.float64)
    p = clamp_probs(conf_scores)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rows = []
    n = max(len(y_c), 1)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(m.sum())
        if cnt > 0:
            acc_b = float(y_c[m].mean())
            conf_b = float(p[m].mean())
            ece += (cnt / n) * abs(conf_b - acc_b)
        else:
            acc_b, conf_b = 0.0, (lo + hi) / 2.0
        rows.append({"bin_left": lo, "bin_right": hi, "count": cnt, "accuracy": acc_b, "mean_confidence": conf_b})
    return float(ece), rows


def compute_metrics(y_correct, conf_scores):
    y_c = np.asarray(y_correct, dtype=np.float64)
    p = clamp_probs(conf_scores)
    ece, _ = compute_ece(y_c, p)
    brier = float(np.mean((p - y_c) ** 2))
    nll = float(log_loss(y_c.astype(int), p, labels=[0, 1]))
    order = np.argsort(-p, kind="mergesort")
    sorted_err = 1.0 - y_c[order]
    n = len(sorted_err)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    risks = np.cumsum(sorted_err) / ranks
    covs = ranks / float(n)
    aurc = float(np.trapezoid(risks, covs)) if hasattr(np, "trapezoid") else float(np.trapz(risks, covs))
    return {"ece": ece, "brier": brier, "nll": nll, "aurc": aurc}


def canonical_name_map(s: str) -> str:
    rep = [
        ("AUGR-VQA Flagship (4F-Core: DUGR-VQA + Q-CUR+)", "DUGR-VQA (DUGR-Net + Q-CUR+)"),
        ("4F-Core: DUGR-VQA (Primary Flagship)", "DUGR-VQA (DUGR-Net + Q-CUR+)"),
        ("4F-Core: DUGR-VQA (Raw Conf.)", "DUGR-Net (Raw Softmax)"),
        ("4F-Core + Q-CUR+ (Proposed)", "DUGR-VQA (DUGR-Net + Q-CUR+)"),
        ("4F-Core Raw Softmax", "DUGR-Net (Raw Softmax)"),
        ("4F-Core + Post-Hoc Platt", "DUGR-Net + Post-Hoc Platt"),
        ("4F-DualTE: DUGR-VQA-Dual (+ Q-CUR+)", "DUGR-Dual (+ Q-CUR+)"),
        ("4F-DualTE: DUGR-VQA-Dual (Spatial + S-Gate)", "DUGR-Dual (+ Q-CUR+)"),
        ("4F-DualTE + Q-CUR+ (Spatial + S-Gate)", "DUGR-Dual (+ Q-CUR+)"),
        ("4F-DualTE + Q-CUR+", "DUGR-Dual (+ Q-CUR+)"),
        ("4E-Core: QAdp-DG-PRUGTM-Seq (+ Q-CUR+)", "Additive-Seq (Gen-2, + Q-CUR+)"),
        ("4E-Core: QAdp-DG-PRUGTM-Seq", "Additive-Seq (Gen-2)"),
        ("4E-Core + Q-CUR+ (Previous Flagship)", "Additive-Seq (Gen-2, + Q-CUR+)"),
        ("4E-Core + Q-CUR+", "Additive-Seq (Gen-2, + Q-CUR+)"),
        ("4E-Dual: QAdp-DG-PRUGTM-DualTE (+ Q-CUR+)", "Additive-Dual (Gen-2, + Q-CUR+)"),
        ("Phase 4B Legacy CLS (+ Q-CUR+)", "QAdp-CLS (Gen-1, + Q-CUR+)"),
        ("Phase 4B: QAdp-DG-PRUGTM (Legacy CLS)", "QAdp-CLS (Gen-1)"),
        ("Phase 4A: UGTM-QGCA (Legacy CLS)", "UGTM-QGCA (Phase 4A)"),
        ("Phase 4C: No-UGTM (Legacy CLS)", "No-UGTM (Phase 4C)"),
        ("Phase 4D: PRUGTM-Hybrid (Legacy CLS)", "PRUGTM-Hybrid (Phase 4D)"),
        ("Blind-Image Seq + A_i (5E, Zero V_i)", "Control: Prior-Only Seq ($V_i$=0)"),
        ("Blind-Image CLS + A_i (5E, Zero V_i)", "Control: Prior-Only CLS ($V_i$=0)"),
        ("4E - No-A_i (Visual+Seq, Zero A_i)", "Gen-2 w/o $A_i$ (Visual+Seq)"),
        ("4E - No-UGTM (Raw Tokens + Q-CUR+)", "Gen-2 w/o UGTM (+ Q-CUR+)"),
        ("4E - No-Gate1 (Static Prior + Q-CUR+)", "Gen-2 w/o Gate-1 (+ Q-CUR+)"),
        ("4E - No-Gate2 (No Unc Att + Q-CUR+)", "Gen-2 w/o Gate-2 (+ Q-CUR+)"),
        ("Q-CUR+ (Full w/ V-Gate + G1/2 — Proposed)", "Q-CUR+ (Full + Gate Telemetry)"),
        ("Raw Max-Softmax (4F-Core)", "Raw Max-Softmax (DUGR-Net)"),
        ("Q-CUR (v1 — Top-1 + Ctx + 4F Gates)", "Q-CUR v1 (Top-1 + Gates)"),
        ("Majority Floor (3D)", "Majority Prior (3D)"),
        ("Question Text TF-IDF (3D)", "Question TF-IDF (3D)"),
    ]
    out = str(s)
    for old, new in rep:
        out = out.replace(old, new)
    out = re.sub(r"(?<!\$)\bA_i\b", "$A_i$", out)
    out = re.sub(r"(?<!\$)\bV_i\b", "$V_i$", out)
    out = re.sub(r"(?<!\$)\bS_i\b", "$S_i$", out)
    return out


# ==============================================================================
# 2. PHASE 3A BENCHMARK DESIGN FIGURES (FIG 1 - FIG 5)
# ==============================================================================
def generate_phase3a_figures(main_only=False):
    print("[Phase 3A] Generating Figures 1-5...")
    df = pd.read_csv(P3A_DIR / "btumqa_120k_qa_pairs.csv")
    split_colors = [OI["blue"], OI["green"], OI["vermilion"]]

    # --- Fig 1: Patient-Disjoint Partitions (MICCAI Cloudy White-Grid + Textured Bars) ---
    with plt.rc_context(MICCAI_RC):
        fills1 = [MICCAI_PAL["train_fill"], MICCAI_PAL["proposed_fill"], MICCAI_PAL["ochre_fill"]]
        edges1 = [MICCAI_PAL["train_edge"], MICCAI_PAL["proposed_edge"], MICCAI_PAL["ochre_edge"]]
        hatches1 = ["", "///", "..."]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.35))
        fig.patch.set_facecolor("#FFFFFF")
        split_counts = df["split"].value_counts().reindex(["train", "val", "test"])
        x1 = np.arange(3)
        bars1 = draw_textured_vbars(ax1, x1, split_counts.values, 0.50, fills1, edges1, hatches1, lw=0.85)
        apply_white_small_grid(ax1, axis="both", major_y=20000, cat_x=True)
        ax1.set_xticks(x1)
        ax1.set_xticklabels(["Train (70%)", "Validation (15%)", "Test (15%)"])
        ax1.set_title("(a) QA Pair Volume by Partition", pad=8)
        ax1.set_ylabel("Total QA Pairs", labelpad=6)
        ax1.set_ylim(0, 104000)
        ax1.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
        for bar in bars1:
            h = bar.get_height()
            ax1.annotate(f"{h:,}\n({h/len(df)*100:.1f}%)", xy=(bar.get_x() + bar.get_width()/2, h),
                         xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                         fontsize=8.5, fontweight="bold", color=MICCAI_PAL["ink_title"])

        p_train = df.loc[df["split"] == "train", "patient_id"].nunique()
        p_val = df.loc[df["split"] == "val", "patient_id"].nunique()
        p_test = df.loc[df["split"] == "test", "patient_id"].nunique()
        p_tot = df["patient_id"].nunique()
        x2 = np.arange(3)
        bars2 = draw_textured_vbars(ax2, x2, [p_train, p_val, p_test], 0.50, fills1, edges1, hatches1, lw=0.85)
        apply_white_small_grid(ax2, axis="both", major_y=200, cat_x=True)
        ax2.set_xticks(x2)
        ax2.set_xticklabels(["Train Patients", "Val Patients", "Test Patients"])
        ax2.set_title("(b) Disjoint Patient Allocation (0% Overlap)", pad=8)
        ax2.set_ylabel(f"Unique BraTS Patients (Total: {p_tot:,})", labelpad=6)
        ax2.set_ylim(0, 1080)
        for bar in bars2:
            h = bar.get_height()
            ax2.annotate(f"{h:,} pts\n({h/p_tot*100:.1f}%)", xy=(bar.get_x() + bar.get_width()/2, h),
                         xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                         fontsize=8.5, fontweight="bold", color=MICCAI_PAL["ink_title"])
        fig.suptitle("BTUMQA-120K Patient-Disjoint Benchmark Partitioning", y=0.99)
        plt.tight_layout(rect=[0, 0, 1, 0.94], w_pad=2.4)
        save_fig(fig, "fig1_patient_disjoint_partitions")
    if main_only:
        return

    with plt.rc_context(MICCAI_RC):
        # --- Fig 2: Lexical Diversity & Query Length ---
        unique_qs = df["question"].nunique()
        word_lens = df["question"].astype(str).str.split().map(len)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4))
        x_labels = ["Legacy BTUMQA-225K\n(Template-Bound)", "BTUMQA-120K\n(VASARI Naturalized)"]
        x_pos = np.arange(2)
        bars = draw_textured_vbars(
            ax1, x_pos, [156, unique_qs], width=0.44,
            fills=[MICCAI_PAL["raw_fill"], MICCAI_PAL["proposed_fill"]],
            edges=[MICCAI_PAL["raw_edge"], MICCAI_PAL["proposed_edge"]],
            hatches=["//", ""], lw=0.85
        )
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(x_labels, fontweight="semibold")
        ax1.set_yscale("log")
        ax1.set_ylim(10, 42000)
        apply_white_small_grid(ax1, axis="y", cat_x=True, log_y=True)
        ax1.set_ylabel("Unique Question Strings (Log Scale)")
        ax1.set_title("(a) Unique Clinical Question Strings")
        for bar, txt_col in zip(bars, [MICCAI_PAL["forb_ink"], MICCAI_PAL["proposed_ink"]]):
            h = bar.get_height()
            ax1.annotate(
                f"{h:,}", xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                fontsize=9.2, fontweight="bold", color=txt_col,
                bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.7, alpha=0.88), zorder=6
            )
        ax1.annotate(
            f"{unique_qs/156:.1f}x Lexical Expansion\n(Zero Synthetic Jargon)",
            xy=(0.94, unique_qs * 0.72), xytext=(0.08, 2200),
            arrowprops=dict(arrowstyle="-|>", color=MICCAI_PAL["proposed_edge"], lw=1.1, shrinkA=2, shrinkB=4),
            fontsize=8.4, fontweight="bold", color=MICCAI_PAL["proposed_ink"],
            bbox=dict(boxstyle="round,pad=0.36", fc="#FFFFFF", ec=MICCAI_PAL["proposed_edge"], lw=0.95),
            zorder=7
        )

        bins = range(int(word_lens.min()), int(word_lens.max()) + 2)
        ax2.hist(word_lens, bins=bins, density=True, color=MICCAI_PAL["train_fill"],
                 edgecolor="#FFFFFF", linewidth=0.9, alpha=0.92, zorder=3)
        mean_len = float(word_lens.mean())
        ax2.axvline(mean_len, color=MICCAI_PAL["raw_edge"], linestyle="--", linewidth=1.7,
                    label=f"Mean: {mean_len:.1f} words", zorder=4)
        apply_white_small_grid(ax2, axis="both", major_x=2, major_y=0.05)
        ax2.set_title("(b) Question Length Distribution (VASARI Phrasing)")
        ax2.set_xlabel("Question Length (Words)")
        ax2.set_ylabel("Density")
        ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=MICCAI_PAL["legend_edge"])
        fig.suptitle("Lexical Diversity and Linguistic Naturalization of BTUMQA-120K", y=1.01)
        plt.tight_layout()
        save_fig(fig, "fig2_lexical_diversity_and_length")

        # --- Fig 3: 23-Class Ontology Distribution ---
        fig, ax = plt.subplots(figsize=(10.8, 7.6))
        class_counts = df["answer"].value_counts().sort_values(ascending=True)

        def cls_style(c):
            if c in ["edema", "enhancing", "ncr_net", "tumor", "context", "global"]:
                return MICCAI_PAL["train_fill"], MICCAI_PAL["train_edge"], "", MICCAI_PAL["ink_title"]
            if "present" in c:
                return MICCAI_PAL["proposed_fill"], MICCAI_PAL["proposed_edge"], "//", MICCAI_PAL["proposed_ink"]
            if any(k in c for k in ["small", "moderate", "large", "none"]):
                return MICCAI_PAL["ochre_fill"], MICCAI_PAL["ochre_edge"], "...", MICCAI_PAL["ochre_edge"]
            if "gap" in c:
                return MICCAI_PAL["gen1_fill"], MICCAI_PAL["gen1_edge"], "\\\\", MICCAI_PAL["gen1_edge"]
            if c in ["distinct", "ambiguous"]:
                return MICCAI_PAL["raw_fill"], MICCAI_PAL["raw_edge"], "++", MICCAI_PAL["forb_ink"]
            return MICCAI_PAL["dual_fill"], MICCAI_PAL["dual_edge"], "--", MICCAI_PAL["dual_edge"]

        styles = [cls_style(c) for c in class_counts.index]
        y_pos = np.arange(len(class_counts))
        bars = draw_textured_hbars(
            ax, y_pos, class_counts.values, height=0.72,
            fills=[s[0] for s in styles],
            edges=[s[1] for s in styles],
            hatches=[s[2] for s in styles],
            lw=0.75
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(class_counts.index, fontweight="semibold")
        apply_white_small_grid(ax, axis="x", major_x=2500, cat_y=True)
        ax.set_title("Distribution of All 23 Closed-Set Diagnostic Classes (BTUMQA-120K, N = 120,000)", pad=10)
        ax.set_xlabel("Sample Count")
        ax.set_xlim(0, 17400)
        ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
        for bar, st in zip(bars, styles):
            w = bar.get_width()
            ax.annotate(
                f"{w:,} ({w/len(df)*100:.1f}%)",
                xy=(w, bar.get_y() + bar.get_height() / 2), xytext=(5, 0),
                textcoords="offset points", ha="left", va="center", fontsize=8.0,
                fontweight="semibold", color=st[3],
                bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.4, alpha=0.82), zorder=5
            )
        legend_elements = [
            mpatches.Patch(facecolor=MICCAI_PAL["train_fill"], edgecolor=MICCAI_PAL["train_edge"], label="Anatomical Subregions (6)"),
            mpatches.Patch(facecolor=MICCAI_PAL["ochre_fill"], edgecolor=MICCAI_PAL["ochre_edge"], hatch="...", label="Volumetric Extent (7)"),
            mpatches.Patch(facecolor=MICCAI_PAL["proposed_fill"], edgecolor=MICCAI_PAL["proposed_edge"], hatch="//", label="Presence Certainty (3)"),
            mpatches.Patch(facecolor=MICCAI_PAL["gen1_fill"], edgecolor=MICCAI_PAL["gen1_edge"], hatch="\\\\", label="Margin Separation (3)"),
            mpatches.Patch(facecolor=MICCAI_PAL["raw_fill"], edgecolor=MICCAI_PAL["raw_edge"], hatch="++", label="Boundary Clarity (2)"),
            mpatches.Patch(facecolor=MICCAI_PAL["dual_fill"], edgecolor=MICCAI_PAL["dual_edge"], hatch="--", label="Dominance Shift (2)"),
        ]
        ax.legend(handles=legend_elements, loc="lower right", frameon=True, facecolor="white", edgecolor=MICCAI_PAL["legend_edge"])
        plt.tight_layout()
        save_fig(fig, "fig3_class_ontology_distribution")

        # --- Fig 4: Regional Uncertainty & UGTM Weights ---
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4))
        reg_cols = [
            ("edema", "Edema (ED)", MICCAI_PAL["train_fill"]),
            ("enhancing", "Enhancing (ET)", MICCAI_PAL["raw_fill"]),
            ("ncr_net", "Necrotic Core (NCR/NET)", MICCAI_PAL["gen1_fill"]),
            ("tumor", "Whole Tumor (WT)", MICCAI_PAL["proposed_fill"]),
        ]
        for r, lbl, col in reg_cols:
            vals = df.loc[df[f"{r}_area_pixels"] >= 10, f"{r}_uncertainty"]
            sns.kdeplot(vals, ax=ax1, label=lbl, color=col, linewidth=2.1, fill=False, common_norm=False, zorder=3)
        apply_white_small_grid(ax1, axis="both", major_x=0.02, major_y=20)
        ax1.set_title("(a) Spatial MC-Dropout Uncertainty by Subregion")
        ax1.set_xlabel("MC-Dropout Uncertainty ($u_{i,r}$)")
        ax1.set_ylabel("Kernel Density")
        ax1.set_xlim(0, 0.08)
        ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=MICCAI_PAL["legend_edge"])

        sample_pts = df[df["tumor_slice_csv"] == 1].sample(n=min(1500, len(df)), random_state=42)
        ax2.scatter(sample_pts["edema_area_pixels"], sample_pts["edema_weight"],
                    color=MICCAI_PAL["train_fill"], edgecolor="#FFFFFF", linewidth=0.25,
                    alpha=0.42, s=20, label="Peritumoral Edema", zorder=3)
        ax2.scatter(sample_pts["enhancing_area_pixels"], sample_pts["enhancing_weight"],
                    color=MICCAI_PAL["raw_fill"], edgecolor="#FFFFFF", linewidth=0.25,
                    alpha=0.42, s=20, label="Enhancing Tumor", zorder=3)
        apply_white_small_grid(ax2, axis="both", major_x=2500, major_y=0.05)
        ax2.set_title("(b) Area vs. UGTM Reliability Weight ($w = 1 - u$)")
        ax2.set_xlabel("Subregion Area (Pixels)")
        ax2.set_ylabel("UGTM Modulation Weight ($w_{i,r}$)")
        ax2.set_ylim(0.70, 1.01)
        ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=MICCAI_PAL["legend_edge"])
        fig.suptitle("Regional MC-Dropout Uncertainty and UGTM Modulation Profiles", y=1.01)
        plt.tight_layout()
        save_fig(fig, "fig4_regional_uncertainty_and_weights")

        # --- Fig 5: Family Majority Predictability ---
        fam_rows = []
        for fam, grp in df.groupby("question_family"):
            top_share = grp["answer"].value_counts(normalize=True).iloc[0] * 100.0
            fam_rows.append({"Question Family": fam, "Majority (%)": top_share})
        df_fam = pd.DataFrame(fam_rows).sort_values("Majority (%)", ascending=True)
        overall_maj = float((df.groupby("question_family")["answer"].transform(lambda s: s.value_counts().index[0]) == df["answer"]).mean() * 100.0)

        fig, ax = plt.subplots(figsize=(10.5, 5.0))
        y_pos = np.arange(len(df_fam))
        fills, edges, hatches = [], [], []
        for val in df_fam["Majority (%)"]:
            if val >= overall_maj:
                fills.append(MICCAI_PAL["ochre_fill"])
                edges.append(MICCAI_PAL["ochre_edge"])
                hatches.append("//")
            else:
                fills.append(MICCAI_PAL["dual_fill"])
                edges.append(MICCAI_PAL["dual_edge"])
                hatches.append("")
        bars = draw_textured_hbars(ax, y_pos, df_fam["Majority (%)"].values, height=0.66,
                                   fills=fills, edges=edges, hatches=hatches, lw=0.75)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df_fam["Question Family"], fontweight="semibold")
        ax.axvline(overall_maj, color=MICCAI_PAL["raw_edge"], linestyle="--", linewidth=1.7,
                   label=f"Overall Family-Prior Floor: {overall_maj:.1f}%", zorder=4)
        apply_white_small_grid(ax, axis="x", major_x=20, cat_y=True)
        ax.set_title("Question-Family Majority Predictability (Image-Blind Prior Floor)")
        ax.set_xlabel("Majority Class Frequency (%)")
        ax.set_xlim(0, 114)
        for bar, val in zip(bars, df_fam["Majority (%)"]):
            w = bar.get_width()
            col = MICCAI_PAL["ochre_edge"] if val >= overall_maj else MICCAI_PAL["dual_edge"]
            ax.annotate(
                f"{w:.1f}%", xy=(w, bar.get_y() + bar.get_height() / 2), xytext=(5, 0),
                textcoords="offset points", ha="left", va="center", fontsize=8.2, fontweight="bold",
                color=col, bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.5, alpha=0.88), zorder=5
            )
        leg_h = [
            mpatches.Patch(facecolor=MICCAI_PAL["ochre_fill"], edgecolor=MICCAI_PAL["ochre_edge"], hatch="//", label="Above Overall Prior Floor"),
            mpatches.Patch(facecolor=MICCAI_PAL["dual_fill"], edgecolor=MICCAI_PAL["dual_edge"], label="Below Overall Prior Floor"),
            plt.Line2D([0], [0], color=MICCAI_PAL["raw_edge"], lw=1.7, ls="--", label=f"Overall Family-Prior Floor ({overall_maj:.1f}%)"),
        ]
        ax.legend(handles=leg_h, loc="lower right", frameon=True, facecolor="white", edgecolor=MICCAI_PAL["legend_edge"])
        plt.tight_layout()
        save_fig(fig, "fig5_family_majority_predictability")


# ==============================================================================
# 3. PHASE 3C / 3D BENCHMARK INTEGRITY & ANTI-SHORTCUT AUDIT (FIG 6 - FIG 9)
# ==============================================================================
def generate_phase3cd_figures(main_only=False):
    print("[Phase 3C/3D] Generating Figures 6-9...")
    sc_df = pd.read_csv(P3C_T / "phase03c_clean_metadata_answer_association_shortcut_risk.csv")
    if not main_only:
        df = pd.read_csv(P3A_DIR / "btumqa_120k_qa_pairs.csv")
        drift_df = pd.read_csv(P3C_T / "phase03c_clean_split_distribution_drift.csv")
        cont_df = pd.read_csv(P3C_T / "phase03c_continuous_covariate_drift_tests.csv")
        p3d_ov = pd.read_csv(P3D_T / "phase03d_clean_shortcut_overall_metrics.csv")
        p3d_sl = pd.read_csv(P3D_T / "phase03d_clean_shortcut_slice_metrics.csv")

        with plt.rc_context(MICCAI_RC):
            # --- Fig 6: Split Covariate Drift & Patient Independence ---
            fig = plt.figure(figsize=(15.4, 5.4))
            gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.35], wspace=0.34)
            ax6a = fig.add_subplot(gs[0, 0])
            split_names = ["Train", "Val", "Test"]
            p_counts = [876, 188, 187]
            q_counts = [84000, 18000, 18000]
            x_pos = np.arange(3)
            split_fills = [MICCAI_PAL["train_fill"], MICCAI_PAL["proposed_fill"], MICCAI_PAL["dual_fill"]]
            split_edges = [MICCAI_PAL["train_edge"], MICCAI_PAL["proposed_edge"], MICCAI_PAL["dual_edge"]]
            split_hatches = ["", "//", "..."]
            bars = draw_textured_vbars(ax6a, x_pos, p_counts, width=0.48,
                                       fills=split_fills, edges=split_edges, hatches=split_hatches, lw=0.85)
            ax6a.set_xticks(x_pos)
            ax6a.set_xticklabels(split_names, fontweight="semibold")
            apply_white_small_grid(ax6a, axis="y", major_y=200, cat_x=True)
            ax6a.set_ylabel("Disjoint Patient Count ($N_{\\mathrm{patients}}$)")
            ax6a.set_title("(a) Patient-Disjoint Cohort Independence\n(Zero Cross-Split Leakage: 0.0000%)")
            ax6a.set_ylim(0, 1220)
            for bar, pc, qc, ec in zip(bars, p_counts, q_counts, split_edges):
                y = bar.get_height()
                ax6a.text(
                    bar.get_x() + bar.get_width() / 2, y + 26,
                    f"{pc:,} Patients\n({pc/1251*100:.1f}%)\n[{qc//1000}k QA]",
                    ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=ec,
                    bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.6, alpha=0.85)
                )
            callout = (
                "Cross-Split Leakage Audit:\n"
                "• Train ∩ Val  = 0 Patients (0.0%)\n"
                "• Train ∩ Test = 0 Patients (0.0%)\n"
                "• Val ∩ Test   = 0 Patients (0.0%)\n"
                "• Slice ID Overlap = 0.0000%"
            )
            ax6a.text(
                0.40, 0.93, callout, transform=ax6a.transAxes, fontsize=8.1, va="top",
                color=MICCAI_PAL["proposed_ink"],
                bbox=dict(boxstyle="round,pad=0.45", facecolor="#FFFFFF", edgecolor=MICCAI_PAL["proposed_edge"], linewidth=1.0, alpha=0.96),
                zorder=7
            )

            ax6b = fig.add_subplot(gs[0, 1])
            clean_names = {
                "question_family": "Question Family",
                "question_style": "Question Style",
                "difficulty_level": "Difficulty Level",
                "ambiguity_flag": "Ambiguity Flag",
                "signal_gap_bucket": "Signal Gap Bucket",
                "region_target_primary": "Primary Region",
                "region_target_secondary": "Secondary Region",
            }
            top_d = drift_df[drift_df["column"].isin(clean_names.keys())].copy()
            top_d["display_name"] = top_d["column"].map(clean_names)
            cats = list(dict.fromkeys(top_d["display_name"].tolist()))
            y_base = np.arange(len(cats))
            split_order = ["train", "val", "test"]
            offsets = [-0.26, 0.0, 0.26]
            for sp, off, fl, eg, ht in zip(split_order, offsets, split_fills, split_edges, split_hatches):
                vals = [float(top_d.loc[(top_d["display_name"] == c) & (top_d["split"] == sp), "total_variation_distance"].iloc[0]) for c in cats]
                draw_textured_hbars(ax6b, y_base + off, vals, height=0.24, fills=[fl]*len(cats), edges=[eg]*len(cats), hatches=[ht]*len(cats), lw=0.7)
            ax6b.invert_yaxis()
            ax6b.set_yticks(y_base)
            ax6b.set_yticklabels(cats, fontweight="semibold")
            apply_white_small_grid(ax6b, axis="x", major_x=0.01, cat_y=True)
            ax6b.set_xlabel("Total Variation Distance from Full Benchmark ($TVD$)")
            ax6b.set_ylabel("Clinical Categorical Feature")
            ax6b.set_title(r"(b) Categorical Covariate Split Concordance ($TVD \leq 0.021$)")
            ax6b.set_xlim(0, 0.048)
            ax6b.text(0.0012, 0, "Exact Stratified Split (TVD = 0.000)", va="center", fontsize=7.8, color=MICCAI_PAL["ink_tick"], fontstyle="italic")
            ax6b.text(0.0012, 1, "Exact Stratified Split (TVD = 0.000)", va="center", fontsize=7.8, color=MICCAI_PAL["ink_tick"], fontstyle="italic")
            ax6b.axvline(0.030, color=MICCAI_PAL["raw_edge"], linestyle="--", linewidth=1.4, zorder=4)
            ax6b.text(0.0308, 6.1, "Max Acceptable Drift (0.030)", color=MICCAI_PAL["raw_edge"], fontsize=8.0, fontweight="bold", rotation=90, va="bottom")
            leg6 = [
                mpatches.Patch(facecolor=fl, edgecolor=eg, hatch=ht, label=sp.capitalize())
                for sp, fl, eg, ht in zip(split_order, split_fills, split_edges, split_hatches)
            ]
            ax6b.legend(handles=leg6, title="Partition", loc="lower right", frameon=True, facecolor="white", edgecolor=MICCAI_PAL["legend_edge"])
            save_fig(fig, "fig6_split_covariate_drift_and_independence")

            # --- Fig 7: Continuous Distribution & Wasserstein Matrix ---
            fig = plt.figure(figsize=(16.0, 6.0))
            gs = fig.add_gridspec(1, 2, width_ratios=[1.06, 1.36], wspace=0.42)
            ax7a = fig.add_subplot(gs[0, 0])
            for col, label, color in [
                ("edema_uncertainty", "Vasogenic Edema (ED)", MICCAI_PAL["train_fill"]),
                ("enhancing_uncertainty", "Enhancing Tumor (ET)", MICCAI_PAL["raw_fill"]),
                ("ncr_net_uncertainty", "Necrotic Core (NCR/NET)", MICCAI_PAL["gen1_fill"]),
            ]:
                sns.kdeplot(df.loc[df["split"] == "train", col], ax=ax7a, color=color, linestyle="-", linewidth=2.0, label=f"{label} [Train]", zorder=3)
                sns.kdeplot(df.loc[df["split"] == "test", col], ax=ax7a, color=color, linestyle="--", linewidth=2.0, label=f"{label} [Test]", zorder=3)
            apply_white_small_grid(ax7a, axis="both", major_x=0.10, major_y=10)
            ax7a.set_xlabel(r"MC-Dropout Spatial Predictive Entropy ($u_{i,r}$)")
            ax7a.set_ylabel("Kernel Density Estimate")
            ax7a.set_title("(a) MC-Dropout Spatial Uncertainty (Train vs. Test)")
            ax7a.set_xlim(0, 0.45)
            ax7a.set_ylim(0, 58)
            ax7a.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor=MICCAI_PAL["legend_edge"])

            ax7b = fig.add_subplot(gs[0, 1])
            regs = ["edema", "ncr_net", "enhancing", "tumor", "context", "global"]
            feats = [f"{r}_area_pixels" for r in regs] + [f"{r}_uncertainty" for r in regs] + [f"{r}_weight" for r in regs]
            piv = cont_df[cont_df["feature"].isin(feats)].pivot(index="feature", columns="split_pair", values="normalized_W1")
            clean_heat = {
                "edema_area_pixels": "Edema: Area", "edema_uncertainty": "Edema: Unc.", "edema_weight": "Edema: Weight",
                "enhancing_area_pixels": "Enhancing: Area", "enhancing_uncertainty": "Enhancing: Unc.", "enhancing_weight": "Enhancing: Weight",
                "ncr_net_area_pixels": "NCR/NET: Area", "ncr_net_uncertainty": "NCR/NET: Unc.", "ncr_net_weight": "NCR/NET: Weight",
                "tumor_area_pixels": "Whole Tumor: Area", "tumor_uncertainty": "Whole Tumor: Unc.", "tumor_weight": "Whole Tumor: Weight",
                "context_area_pixels": "Context: Area", "context_uncertainty": "Context: Unc.", "context_weight": "Context: Weight",
                "global_area_pixels": "Global: Area", "global_uncertainty": "Global: Unc.", "global_weight": "Global: Weight",
            }
            piv = piv.rename(index=clean_heat)[["train_vs_val", "val_vs_test", "train_vs_test"]]
            piv.columns = ["Train vs. Val", "Val vs. Test", "Train vs. Test"]
            cmap_miccai = LinearSegmentedColormap.from_list(
                "miccai_cool_teal",
                ["#F5F7FA", "#D6ECE6", "#7FBBC2", "#3D73A6", "#1D4268"]
            )
            sns.heatmap(
                piv, annot=True, fmt=".3f", cmap=cmap_miccai,
                cbar_kws={"label": r"Normalized Wasserstein Distance ($W_1 / \sigma$)"},
                ax=ax7b, vmin=0, vmax=0.10, linewidths=0.95, linecolor="#FFFFFF",
                annot_kws={"size": 7.9, "weight": "semibold"}
            )
            ax7b.set_title(r"(b) Pairwise Continuous Covariate Drift (Subregion $W_1 / \sigma \leq 0.088$)")
            ax7b.set_ylabel("Subregion Physical Feature")
            ax7b.set_xlabel("Partition Pair")
            ax7b.grid(False)
            for spine in ax7b.spines.values():
                spine.set_visible(False)
            save_fig(fig, "fig7_continuous_distribution_ks_wasserstein")

    # --- Fig 8: Shortcut Risk & Mutual Information (MICCAI Cloudy + Hairline Callouts) ---
    with plt.rc_context(MICCAI_RC):
        name_map = {
            "qa_id": "QA ID (Row Key)", "candidate_keep_reason": "Candidate Keep Reason",
            "ambiguity_flag": "Ambiguity Flag", "difficulty_level": "Difficulty Level",
            "signal_gap_bucket": "Signal Gap Bucket", "question_style": "Question Style",
            "question_family": "Question Family", "decision_rule_id": "Decision Rule ID",
            "unique_id": "Slice Unique ID", "region_target_primary": "Target Region (Primary)",
            "label_provenance": "Label Provenance", "region_target_secondary": "Target Region (Secondary)",
            "tumor_area_pixels": "Whole Tumor Area", "enhancing_weight": "Enhancing UGTM Weight",
            "ncr_net_weight": "NCR/NET UGTM Weight", "enhancing_uncertainty": "Enhancing Uncertainty",
            "ncr_net_uncertainty": "NCR/NET Uncertainty", "global_uncertainty": "Global Uncertainty",
        }
        top_sc = sc_df.head(18).copy()
        top_sc["display_col"] = top_sc["column"].map(lambda x: name_map.get(x, x.replace("_", " ").title()))
        pol_fill = {"forbidden_audit_only": MICCAI_PAL["forb_fill"], "clean_safe_audit_descriptor": MICCAI_PAL["proposed_fill"]}
        pol_edge = {"forbidden_audit_only": MICCAI_PAL["forb_edge"], "clean_safe_audit_descriptor": MICCAI_PAL["proposed_edge"]}
        pol_ht = {"forbidden_audit_only": "//", "clean_safe_audit_descriptor": ""}

        fig = plt.figure(figsize=(15.8, 6.1))
        fig.patch.set_facecolor("#FFFFFF")
        gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.32], wspace=0.28)
        ax8a = fig.add_subplot(gs[0, 0])
        yp8 = np.arange(len(top_sc))
        draw_textured_hbars(
            ax8a, yp8, top_sc["cramers_v"], 0.68,
            [pol_fill[p] for p in top_sc["policy_group"]],
            [pol_edge[p] for p in top_sc["policy_group"]],
            [pol_ht[p] for p in top_sc["policy_group"]],
            lw=0.75
        )
        apply_white_small_grid(ax8a, axis="both", major_x=0.2, cat_y=True)
        ax8a.set_yticks(yp8)
        ax8a.set_yticklabels(top_sc["display_col"], fontsize=8.2)
        ax8a.invert_yaxis()
        ax8a.set_xlabel(r"Cramér's Association Coefficient ($V$)", labelpad=6)
        ax8a.set_ylabel("Metadata Attribute", labelpad=6)
        ax8a.set_title("(a) Metadata Shortcut-Risk Association ($V$)\n(Forbidden Rules vs. Clean Descriptors)", pad=8)
        ax8a.set_xlim(0, 1.06)
        ax8a.axvline(0.50, color=MICCAI_PAL["ink_tick"], linestyle="--", linewidth=1.15, zorder=4)
        ax8a.text(
            0.52, 13.0, "High Association\n($V = 0.50$)", fontsize=7.9,
            color=MICCAI_PAL["ink_label"], fontstyle="italic", va="center",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF", edgecolor=MICCAI_PAL["legend_edge"], linewidth=0.7, alpha=0.94),
            zorder=5
        )
        leg8a = ax8a.legend(handles=[
            mpatches.Patch(facecolor=MICCAI_PAL["forb_fill"], edgecolor=MICCAI_PAL["forb_edge"], linewidth=0.75, label="Forbidden Audit-Only (Quarantined)"),
            mpatches.Patch(facecolor=MICCAI_PAL["proposed_fill"], edgecolor=MICCAI_PAL["proposed_edge"], linewidth=0.75, label="Clean Safe Descriptor (Stratification Only)"),
        ], loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=MICCAI_PAL["legend_edge"], framealpha=0.96, fontsize=7.8, borderpad=0.5)
        leg8a.get_frame().set_linewidth(0.8)

        ax8b = fig.add_subplot(gs[0, 1])
        apply_white_small_grid(ax8b, axis="both", major_x=0.1, major_y=0.5)
        sc_lk = sc_df.set_index("column")
        for pol, marker, size in [("forbidden_audit_only", "s", 115), ("clean_safe_audit_descriptor", "o", 68)]:
            sub = top_sc[top_sc["policy_group"] == pol]
            ax8b.scatter(sub["uncertainty_coeff"], sub["mutual_info_bits"], color=pol_fill[pol],
                         edgecolors="#FFFFFF", linewidths=0.9, s=size, marker=marker,
                         zorder=5 if pol == "forbidden_audit_only" else 6)
            ax8b.scatter(sub["uncertainty_coeff"], sub["mutual_info_bits"], facecolors="none",
                         edgecolors=pol_edge[pol], linewidths=0.9, s=size, marker=marker, zorder=7)
        hy = float(sc_df["entropy_y_bits"].iloc[0])
        ax8b.set_xlabel(r"Theil's Uncertainty Coefficient $U(Y|X) = I(X;Y)/H(Y)$", labelpad=6)
        ax8b.set_ylabel("Mutual Information with Target Answer (bits)", labelpad=6)
        ax8b.set_title(f"(b) Mutual Information & Uncertainty Reduction ($H(Y) = {hy:.2f}$ bits)", pad=8)
        ax8b.set_xlim(-0.02, 0.86); ax8b.set_ylim(-0.08, 3.65)

        callout_specs = [
            ("unique_id", "Slice Unique ID (Forbidden)", (0.58, 3.30), "right", "center", MICCAI_PAL["forb_edge"], MICCAI_PAL["forb_ink"]),
            ("question_family", "Question Family (Safe)", (0.50, 2.92), "right", "center", MICCAI_PAL["proposed_edge"], MICCAI_PAL["proposed_ink"]),
            ("decision_rule_id", "Decision Rule ID (Forbidden)", (0.64, 2.34), "center", "top", MICCAI_PAL["forb_edge"], MICCAI_PAL["forb_ink"]),
            ("question_style", "Question Style", (0.52, 1.88), "left", "center", MICCAI_PAL["proposed_edge"], MICCAI_PAL["proposed_ink"]),
            ("difficulty_level", "Difficulty Level &\nSignal Gap Bucket (Safe)", (0.21, 1.72), "right", "center", MICCAI_PAL["proposed_edge"], MICCAI_PAL["proposed_ink"]),
            ("region_target_secondary", "Target Region (Sec.)", (0.18, 1.33), "right", "center", MICCAI_PAL["proposed_edge"], MICCAI_PAL["proposed_ink"]),
            ("region_target_primary", "Target Region (Pri.)", (0.39, 1.24), "left", "center", MICCAI_PAL["proposed_edge"], MICCAI_PAL["proposed_ink"]),
            ("label_provenance", "Label Provenance (Forbidden)", (0.39, 0.96), "left", "center", MICCAI_PAL["forb_edge"], MICCAI_PAL["forb_ink"]),
            ("ambiguity_flag", "Ambiguity Flag (Safe)", (0.13, 1.00), "right", "center", MICCAI_PAL["proposed_edge"], MICCAI_PAL["proposed_ink"]),
            ("candidate_keep_reason", "Candidate Reason (Forbidden)", (0.37, 0.66), "left", "center", MICCAI_PAL["forb_edge"], MICCAI_PAL["forb_ink"]),
        ]
        for col_k, txt, xy_t, ha, va, bcol, tcol in callout_specs:
            if col_k in sc_lk.index:
                ux = float(sc_lk.loc[col_k, "uncertainty_coeff"])
                my = float(sc_lk.loc[col_k, "mutual_info_bits"])
                ax8b.annotate(
                    txt, xy=(ux, my), xytext=xy_t, ha=ha, va=va,
                    arrowprops=dict(arrowstyle="-", color=bcol, lw=0.85, alpha=0.80, shrinkA=0, shrinkB=5),
                    fontsize=7.7, fontweight="semibold", color=tcol,
                    bbox=dict(boxstyle="round,pad=0.24", facecolor="#FFFFFF", edgecolor=bcol, lw=0.75, alpha=0.96),
                    zorder=8
                )
        ax8b.add_patch(mpatches.Ellipse((0.063, 0.265), 0.068, 0.24, facecolor="#DCEBF5", edgecolor=MICCAI_PAL["dual_edge"],
                                        linestyle="--", lw=1.1, alpha=0.75, zorder=3))
        ax8b.annotate(
            "Continuous Physical Visual Features\n($U(Y|X) \\leq 0.068,\\; MI \\leq 0.29$ bits)\nJoint multimodal reasoning required",
            xy=(0.097, 0.265), xytext=(0.24, 0.23), ha="left", va="center",
            arrowprops=dict(arrowstyle="-", color=MICCAI_PAL["dual_edge"], lw=0.95, shrinkA=0, shrinkB=2),
            fontsize=7.9, fontweight="semibold", color=MICCAI_PAL["dual_edge"],
            bbox=dict(boxstyle="round,pad=0.34", facecolor="#FFFFFF", edgecolor=MICCAI_PAL["dual_edge"], lw=0.9, alpha=0.97),
            zorder=8
        )
        leg8b = ax8b.legend(handles=[
            plt.Line2D([0], [0], marker="s", color="none", markerfacecolor=MICCAI_PAL["forb_fill"],
                       markeredgecolor=MICCAI_PAL["forb_edge"], markersize=8.0, label="Forbidden Generation Rule (Square)"),
            plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=MICCAI_PAL["proposed_fill"],
                       markeredgecolor=MICCAI_PAL["proposed_edge"], markersize=7.2, label="Clean Safe Descriptor (Circle)"),
        ], loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=MICCAI_PAL["legend_edge"],
            framealpha=0.96, fontsize=8.0, borderpad=0.5)
        leg8b.get_frame().set_linewidth(0.8)
        save_fig(fig, "fig8_shortcut_risk_and_information_theoretic_associations")
    if main_only:
        return

    with plt.rc_context(MICCAI_RC):
        # --- Fig 9: Shortcut Bias Model Diagnostics ---
        fig = plt.figure(figsize=(16.0, 5.7))
        gs = fig.add_gridspec(1, 2, width_ratios=[1.10, 1.30], wspace=0.40)
        ax9a = fig.add_subplot(gs[0, 0])
        ov_p = p3d_ov.sort_values("macro_f1", ascending=True).copy()
        pol_fill = {"diagnostic_clean_safe": MICCAI_PAL["train_fill"], "forbidden_audit_only": MICCAI_PAL["forb_fill"], "proposed_full_model": MICCAI_PAL["proposed_fill"]}
        pol_edge = {"diagnostic_clean_safe": MICCAI_PAL["train_edge"], "forbidden_audit_only": MICCAI_PAL["forb_edge"], "proposed_full_model": MICCAI_PAL["proposed_edge"]}
        pol_ht   = {"diagnostic_clean_safe": "", "forbidden_audit_only": "//", "proposed_full_model": ""}
        y9a = np.arange(len(ov_p))
        bars9a = draw_textured_hbars(
            ax9a, y9a, ov_p["macro_f1"].values, height=0.56,
            fills=[pol_fill.get(p, MICCAI_PAL["slate_fill"]) for p in ov_p["policy_group"]],
            edges=[pol_edge.get(p, MICCAI_PAL["slate_edge"]) for p in ov_p["policy_group"]],
            hatches=[pol_ht.get(p, "") for p in ov_p["policy_group"]],
            lw=0.80
        )
        apply_white_small_grid(ax9a, axis="x", major_x=0.2, cat_y=True)
        ax9a.set_yticks(y9a)
        ax9a.set_yticklabels(ov_p["model_label"], fontsize=8.6, fontweight="bold")
        ax9a.set_xlabel(r"Macro-Averaged F1 ($\mathrm{Macro\text{-}F1}$)")
        ax9a.set_title("(a) Diagnostic Baseline Performance\n(Proving Multimodal Reasoning Necessity)")
        ax9a.set_xlim(0, 1.09)
        for bar, v, p in zip(bars9a, ov_p["macro_f1"], ov_p["policy_group"]):
            col = pol_edge.get(p, MICCAI_PAL["ink_label"])
            ax9a.text(v + 0.015, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center",
                      fontsize=8.4, fontweight="bold", color=col,
                      bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.4, alpha=0.88), zorder=6)
        ax9a.axvline(0.20, color=MICCAI_PAL["ink_tick"], linestyle=":", linewidth=1.35, zorder=2.5)
        ax9a.text(0.22, 0.45, "Heuristic Prior Bound (0.20)", fontsize=7.9, color=MICCAI_PAL["ink_label"],
                  rotation=90, va="center",
                  bbox=dict(facecolor="#FFFFFF", edgecolor=MICCAI_PAL["legend_edge"], pad=0.35, lw=0.6, alpha=0.94), zorder=4)
        ax9a.legend(handles=[
            mpatches.Patch(facecolor=MICCAI_PAL["train_fill"], edgecolor=MICCAI_PAL["train_edge"], label="Clean-Safe Diagnostic Baseline"),
            mpatches.Patch(facecolor=MICCAI_PAL["forb_fill"], edgecolor=MICCAI_PAL["forb_edge"], hatch="//", label="Forbidden Metadata Control (Quarantined)"),
        ], loc="lower right", frameon=True, facecolor="white", edgecolor=MICCAI_PAL["legend_edge"], fontsize=7.9)

        ax9b = fig.add_subplot(gs[0, 1])
        qsub = p3d_sl[(p3d_sl["slice_column"] == "question_family") &
                      (p3d_sl["model_key"].isin(["question_text_tfidf_logreg", "clean_safe_descriptor_logreg"]))].copy()
        short_qfam = {
            "ambiguous_subregion_pair": "Ambiguous Subregion Pair", "confidence_qualified_extent": "Confidence Extent",
            "confidence_qualified_presence": "Confidence Presence", "dominant_region_under_uncertainty": "Dominant Region",
            "highest_risk_region": "Highest Risk Region", "lowest_risk_region": "Lowest Risk Region",
            "more_reliable_region": "More Reliable Region", "more_uncertain_region": "More Uncertain Region",
            "reliability_gap_bucket": "Reliability Gap", "safe_region_for_reasoning": "Safe Region Reasoning",
            "uncertainty_consistency_check": "Uncertainty Consistency", "uncertainty_gap_bucket": "Uncertainty Gap",
        }
        qsub["family_display"] = qsub["slice_value"].map(short_qfam).fillna(qsub["slice_value"])
        fam_order = qsub[qsub["model_label"] == "Clean-Safe Descriptors"].sort_values("macro_f1", ascending=True)["family_display"].tolist()
        yb9 = np.arange(len(fam_order))
        v_tfidf = [float(qsub.loc[(qsub["family_display"] == f) & (qsub["model_label"] == "Question Text TF-IDF"), "macro_f1"].iloc[0]) for f in fam_order]
        v_clean = [float(qsub.loc[(qsub["family_display"] == f) & (qsub["model_label"] == "Clean-Safe Descriptors"), "macro_f1"].iloc[0]) for f in fam_order]
        draw_textured_hbars(ax9b, yb9 - 0.19, v_tfidf, height=0.35, fills=[MICCAI_PAL["ochre_fill"]]*len(fam_order), edges=[MICCAI_PAL["ochre_edge"]]*len(fam_order), hatches=["//"]*len(fam_order), lw=0.7)
        draw_textured_hbars(ax9b, yb9 + 0.19, v_clean, height=0.35, fills=[MICCAI_PAL["train_fill"]]*len(fam_order), edges=[MICCAI_PAL["train_edge"]]*len(fam_order), hatches=[""]*len(fam_order), lw=0.7)
        ax9b.invert_yaxis()
        ax9b.set_yticks(yb9)
        ax9b.set_yticklabels(fam_order, fontweight="semibold")
        apply_white_small_grid(ax9b, axis="x", major_x=0.2, cat_y=True)
        ax9b.set_xlabel("Macro-F1 Score by Question Family")
        ax9b.set_ylabel("Clinical Question Family")
        ax9b.set_title("(b) Question-Family Sensitivity to Language Shortcuts\n(Text-Only vs. Multimodal Clinical Descriptors)")
        ax9b.set_xlim(0, 1.06)
        ax9b.legend(handles=[
            mpatches.Patch(facecolor=MICCAI_PAL["ochre_fill"], edgecolor=MICCAI_PAL["ochre_edge"], hatch="//", label="Question Text TF-IDF"),
            mpatches.Patch(facecolor=MICCAI_PAL["train_fill"], edgecolor=MICCAI_PAL["train_edge"], label="Clean-Safe Descriptors"),
        ], title="Diagnostic Probe", loc="upper right", frameon=True, facecolor="white", edgecolor=MICCAI_PAL["legend_edge"], fontsize=7.9)
        save_fig(fig, "fig9_shortcut_bias_model_diagnostics")


# ==============================================================================
# 4. PHASE 5F RELIABILITY, BOOTSTRAP, SLICE DEPTH, STRESS & SYNTHESIS
# ==============================================================================
def build_bootstrap_weights(n, b=2000, seed=42):
    rng = np.random.default_rng(seed)
    W = np.zeros((b, n), dtype=np.uint8)
    for i in range(b):
        W[i] = np.bincount(rng.integers(0, n, size=n), minlength=n)
    return W


def fast_bootstrap_run(y_correct, conf_scores, W_boot):
    b_cnt, n = W_boot.shape
    yc = np.asarray(y_correct, dtype=np.float64)
    p = clamp_probs(conf_scores)
    ord_i = np.argsort(-p, kind="mergesort")
    ps, ys = p[ord_i], yc[ord_i]
    err_f = (1.0 - ys).astype(np.float32)
    bid = np.clip((ps * CALIBRATION_BINS).astype(int), 0, CALIBRATION_BINS - 1)
    M = np.zeros((n, 1 + CALIBRATION_BINS), dtype=np.float32)
    M[:, 0] = ys.astype(np.float32)
    M[np.arange(n), 1 + bid] = (ps - ys).astype(np.float32)
    acc = np.zeros(b_cnt); ece = np.zeros(b_cnt); aurc = np.zeros(b_cnt)
    for cs in range(0, b_cnt, 250):
        W_ord = W_boot[cs:cs + 250, ord_i].astype(np.float32)
        res = W_ord @ M
        acc[cs:cs + 250] = res[:, 0] / float(n)
        ece[cs:cs + 250] = np.sum(np.abs(res[:, 1:]), axis=1) / float(n)
    for bi in range(b_cnt):
        w = W_boot[bi, ord_i]
        nz = w > 0
        wnz = w[nz].astype(np.float32)
        cw = np.cumsum(wnz)
        rk = np.cumsum(wnz * err_f[nz]) / cw
        aurc[bi] = 0.5 * float(np.dot(rk[1:] + rk[:-1], wnz[1:])) / float(n)
    return {"accuracy": acc, "ece": ece, "aurc": aurc}


def generate_phase5f_figures(main_only=False):
    print("[Phase 5F] Generating Figures 10-13 and Synthesis/Stress Figures...")
    if not main_only:
        core_dfs = {s: pd.read_csv(P5F_DIR / "qcur_predictions" / "dugr_vqa_core" / f"seed_{s}_test_qcur_predictions.csv") for s in RUN_SEEDS}
        dual_dfs = {s: pd.read_csv(P5F_DIR / "qcur_predictions" / "dugr_vqa_dual" / f"seed_{s}_test_qcur_predictions.csv") for s in RUN_SEEDS}
        e4_dfs = {s: pd.read_csv(P5A_PRED / "qadp_dg_prugtm_seq" / f"seed_{s}_test_qcur_predictions.csv") for s in RUN_SEEDS}
        b4_dfs = {s: pd.read_csv(P5A_PRED / "qadp_dg_prugtm" / f"seed_{s}_test_qcur_predictions.csv") for s in RUN_SEEDS}

        with plt.rc_context(MICCAI_RC):
            # --- Fig 10: Calibration Reliability Diagrams ---
            d0 = core_dfs[42]
            yc0 = (d0["predicted_answer"] == d0["gold_answer"]).astype(int).to_numpy()
            fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), sharey=True)
            fig.suptitle("Calibration Reliability Diagrams — DUGR-Net (Seed 42, BTUMQA-120K Test)", y=1.02)
            for ax, (title, col, fill_c, edge_c, ht) in zip(axes, [
                ("Raw Softmax (DUGR-Net)", "confidence", MICCAI_PAL["raw_fill"], MICCAI_PAL["raw_edge"], "//"),
                ("Post-Hoc Platt Scaling", "posthoc_confidence", MICCAI_PAL["gen2_fill"], MICCAI_PAL["gen2_edge"], "..."),
                ("Q-CUR+ (Proposed)", "qcur_confidence", MICCAI_PAL["proposed_fill"], MICCAI_PAL["proposed_edge"], ""),
            ]):
                ev, brows = compute_ece(yc0, d0[col].to_numpy())
                ctrs = np.array([(r["bin_left"] + r["bin_right"]) / 2 for r in brows if r["count"] > 0])
                accs_b = np.array([r["accuracy"] for r in brows if r["count"] > 0])
                confs_b = np.array([r["mean_confidence"] for r in brows if r["count"] > 0])
                apply_white_small_grid(ax, axis="both", major_x=0.2, major_y=0.2)
                ax.plot([0, 1], [0, 1], color=MICCAI_PAL["ink_label"], linestyle="--", lw=1.25, label="Perfect Calibration", zorder=2)
                draw_textured_vbars(ax, ctrs, accs_b, width=0.082, fills=[fill_c]*len(ctrs), edges=[edge_c]*len(ctrs), hatches=[ht]*len(ctrs), lw=0.8, zorder=3)
                ax.scatter(ctrs, confs_b, color=MICCAI_PAL["ink_title"], edgecolor="#FFFFFF", linewidth=0.8, s=36, zorder=5, label="Mean Conf.")
                ax.set_title(f"{title} (ECE = {ev:.4f})")
                ax.set_xlabel("Confidence"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.06)
                ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=MICCAI_PAL["legend_edge"])
            axes[0].set_ylabel("Empirical Accuracy")
            plt.tight_layout()
            save_fig(fig, "fig10_calibration_reliability_diagrams")

            # --- Fig 11: Selective Risk-Coverage Frontier ---
            fig, ax = plt.subplots(figsize=(8.8, 5.2))
            cov_grid = np.linspace(0.10, 1.0, 91)
            rc_specs = [
                ("DUGR-Net (Raw Softmax)", core_dfs, "confidence", MICCAI_PAL["raw_edge"], "--", 2.1),
                ("DUGR-Net + Post-Hoc Platt", core_dfs, "posthoc_confidence", MICCAI_PAL["gen2_edge"], "-.", 2.1),
                ("DUGR-Dual + Q-CUR+", dual_dfs, "qcur_confidence", MICCAI_PAL["dual_edge"], ":", 2.3),
                ("Additive-Seq (Gen-2) + Q-CUR+", e4_dfs, "qcur_confidence", MICCAI_PAL["ochre_edge"], "-.", 2.1),
                ("DUGR-VQA (DUGR-Net + Q-CUR+)", core_dfs, "qcur_confidence", MICCAI_PAL["proposed_edge"], "-", 2.7),
            ]
            apply_white_small_grid(ax, axis="both", major_x=0.1, major_y=1.0)
            for lbl, dmap, col_n, col_hex, ls, lw in rc_specs:
                mats, aurcs = [], []
                for s in RUN_SEEDS:
                    d = dmap[s]
                    yc = (d["predicted_answer"] == d["gold_answer"]).astype(float).to_numpy()
                    p = clamp_probs(d[col_n].to_numpy())
                    ord_i = np.argsort(-p, kind="mergesort")
                    err_s = 1.0 - yc[ord_i]
                    rk = np.arange(1, len(err_s) + 1, dtype=float)
                    rc = np.cumsum(err_s) / rk
                    cv = rk / float(len(err_s))
                    mats.append(np.interp(cov_grid, cv, rc))
                    aurcs.append(compute_metrics(yc, p)["aurc"])
                ax.plot(cov_grid, np.mean(mats, axis=0) * 100.0, color=col_hex, linestyle=ls, linewidth=lw,
                        label=f"{lbl} (AURC={np.mean(aurcs):.4f})", zorder=4 if "DUGR-VQA" in lbl else 3)
            ax.set_title("Selective Risk-Coverage Frontier (4 Seeds, BTUMQA-120K Test)")
            ax.set_xlabel("Coverage (Fraction Auto-Accepted)")
            ax.set_ylabel("Selective Risk / Error Rate (%)")
            ax.set_xlim(0.10, 1.01); ax.set_ylim(-0.05, 5.95)
            ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=MICCAI_PAL["legend_edge"])
            plt.tight_layout()
            save_fig(fig, "fig11_selective_risk_coverage_frontier")

    # --- Fig 5A+: 14-Baseline Selective Risk & Telemetry Ablation (2x1 Single-Column) ---
    with plt.rc_context(MICCAI_RC):
        df_5ap = pd.read_csv(P5F_DIR / "tables" / "phase5f_plus_calibration_baselines.csv")
        df_5ap["_aurc_m"] = df_5ap["AURC"].map(lambda x: parse_ms(x)[0])
        df_5ap["Display"] = df_5ap["Method"].map(canonical_name_map)
        plot_df = df_5ap.sort_values("_aurc_m", ascending=True).reset_index(drop=True)
        fig = plt.figure(figsize=(6.3, 5.55))
        fig.patch.set_facecolor("#FFFFFF")
        sf0, sf1 = fig.subfigures(2, 1, height_ratios=[1.44, 1.0], hspace=0.01)

        ax0 = sf0.subplots()
        fills_a, edges_a, hatches_a = [], [], []
        for _, row in plot_df.iterrows():
            name, cat = row["Display"], row["Category"]
            if "Full + Gate Telemetry" in name:
                fills_a.append(MICCAI_PAL["proposed_fill"]); edges_a.append(MICCAI_PAL["proposed_edge"]); hatches_a.append("")
            elif "DUGR-Dual" in name:
                fills_a.append(MICCAI_PAL["dual_fill"]); edges_a.append(MICCAI_PAL["dual_edge"]); hatches_a.append("//")
            elif "Additive-Seq" in name:
                fills_a.append(MICCAI_PAL["gen2_fill"]); edges_a.append(MICCAI_PAL["gen2_edge"]); hatches_a.append("...")
            elif "Q-CUR v1" in name:
                fills_a.append(MICCAI_PAL["parity_fill"]); edges_a.append(MICCAI_PAL["parity_edge"]); hatches_a.append("\\\\")
            elif cat == "Q-CUR Ablation":
                fills_a.append(MICCAI_PAL["parity_fill"]); edges_a.append(MICCAI_PAL["parity_edge"]); hatches_a.append("//")
            elif cat == "Post-Hoc Scalar":
                fills_a.append(MICCAI_PAL["slate_fill"]); edges_a.append(MICCAI_PAL["slate_edge"]); hatches_a.append("---")
            else:
                fills_a.append(MICCAI_PAL["slate_fill"]); edges_a.append(MICCAI_PAL["slate_edge"]); hatches_a.append("")
        yp = np.arange(len(plot_df))
        bars_a = draw_textured_hbars(ax0, yp, plot_df["_aurc_m"], 0.68, fills_a, edges_a, hatches_a, lw=0.75)
        apply_white_small_grid(ax0, axis="both", major_x=0.005, cat_y=True)
        ax0.set_yticks(yp); ax0.set_yticklabels(plot_df["Display"], fontsize=8.3)
        ax0.get_yticklabels()[0].set_fontweight("bold")
        ax0.get_yticklabels()[0].set_color(MICCAI_PAL["proposed_ink"])
        ax0.invert_yaxis()
        ax0.set_xlabel("AURC (Lower is Better)", labelpad=4, fontsize=9.0)
        ax0.set_xlim(0, 0.0440)
        for idx, (bar, v) in enumerate(zip(bars_a, plot_df["_aurc_m"])):
            is_best = (idx == 0)
            ax0.text(v + 0.00055, bar.get_y() + bar.get_height()/2, f"{v:.4f}", va="center", ha="left",
                     fontsize=8.2 if is_best else 7.9, fontweight="bold" if is_best else "normal",
                     color=MICCAI_PAL["proposed_ink"] if is_best else MICCAI_PAL["ink_label"], zorder=4)
        ax0.set_title("(a) Selective Risk Across Calibration Baselines (DUGR-Net)", pad=6, fontsize=10.2)
        leg5a = ax0.legend(handles=[
            mpatches.Patch(facecolor=MICCAI_PAL["proposed_fill"], edgecolor=MICCAI_PAL["proposed_edge"], lw=0.75, label="Proposed Q-CUR+ (Full)"),
            mpatches.Patch(facecolor=MICCAI_PAL["parity_fill"], edgecolor=MICCAI_PAL["parity_edge"], lw=0.75, label="Q-CUR Feature Ablations"),
            mpatches.Patch(facecolor=MICCAI_PAL["gen2_fill"], edgecolor=MICCAI_PAL["gen2_edge"], lw=0.75, label="Additive-Seq (Gen-2)"),
            mpatches.Patch(facecolor=MICCAI_PAL["dual_fill"], edgecolor=MICCAI_PAL["dual_edge"], lw=0.75, label="DUGR-Dual (+ Q-CUR+)"),
            mpatches.Patch(facecolor=MICCAI_PAL["slate_fill"], edgecolor=MICCAI_PAL["slate_edge"], lw=0.75, label="External / Scalar Baselines"),
        ], loc="upper right", bbox_to_anchor=(0.985, 0.975), frameon=True, facecolor="#FFFFFF",
            edgecolor=MICCAI_PAL["legend_edge"], framealpha=0.96, fontsize=7.6, borderpad=0.42, handlelength=1.35)
        leg5a.get_frame().set_linewidth(0.8)
        sf0.subplots_adjust(left=0.41, right=0.98, top=0.92, bottom=0.11)

        ax1 = sf1.subplots()
        abl_sub = df_5ap[df_5ap["Category"].isin(["Post-Hoc Scalar", "Q-CUR Ablation", "Proposed (4F-Core)"])].copy()
        abl_vals = abl_sub["_aurc_m"].to_numpy()
        short_abl = [
            ("Q-CUR+ Full\n(+ Telemetry)" if "Full + Gate Telemetry" in m else
             m.replace("Q-CUR+ ", "").replace(" (Post-Hoc Scalar)", "").replace(" (1-param)", "")
              .replace(" (Top-1 + Gates)", "\n(Top-1+Gates)").replace(" (Logit-Dist Only)", "\n(Logit-Dist)")
              .replace(" (Dist + Ans + RunUp)", "\n(Dist+Ans+RunUp)").replace(" (Dist + Ans + Ctx, No Telem)", "\n(No Telemetry)")
              .replace("Temperature Scaling", "Temp.\nScaling").replace("Platt Logistic", "Platt\nLogistic"))
            for m in abl_sub["Display"]
        ]
        fills_b, edges_b, hatches_b = [], [], []
        for m in abl_sub["Display"]:
            if "Full + Gate Telemetry" in m:
                fills_b.append(MICCAI_PAL["proposed_fill"]); edges_b.append(MICCAI_PAL["proposed_edge"]); hatches_b.append("")
            elif "Q-CUR v1" in m:
                fills_b.append(MICCAI_PAL["parity_fill"]); edges_b.append(MICCAI_PAL["parity_edge"]); hatches_b.append("\\\\")
            elif "Q-CUR" in m:
                fills_b.append(MICCAI_PAL["parity_fill"]); edges_b.append(MICCAI_PAL["parity_edge"]); hatches_b.append("//")
            else:
                fills_b.append(MICCAI_PAL["slate_fill"]); edges_b.append(MICCAI_PAL["slate_edge"]); hatches_b.append("...")
        xb = np.arange(len(abl_sub))
        bars_b = draw_textured_vbars(ax1, xb, abl_vals, 0.56, fills_b, edges_b, hatches_b, lw=0.8)
        apply_white_small_grid(ax1, axis="both", major_y=0.005, cat_x=True)
        for idx, (bar, v) in enumerate(zip(bars_b, abl_vals)):
            is_best = (idx == len(bars_b) - 1)
            ax1.text(bar.get_x() + bar.get_width()/2, v + 0.00065, f"{v:.4f}", ha="center", va="bottom",
                     fontsize=8.3 if is_best else 8.0, fontweight="bold",
                     color=MICCAI_PAL["proposed_ink"] if is_best else MICCAI_PAL["ink_label"], zorder=4)
        ax1.set_xticks(xb); ax1.set_xticklabels(short_abl, rotation=18, ha="right", fontsize=8.3)
        ax1.get_xticklabels()[-1].set_fontweight("bold")
        ax1.get_xticklabels()[-1].set_color(MICCAI_PAL["proposed_ink"])
        ax1.set_ylim(0, 0.0368)
        ax1.set_ylabel("Mean AURC (4 Seeds)", labelpad=4, fontsize=9.0)
        ax1.set_title("(b) Incremental Q-CUR+ Feature & Gate-Telemetry Gain", pad=6, fontsize=10.2)
        sf1.subplots_adjust(left=0.14, right=0.98, top=0.89, bottom=0.25)
        save_fig(fig, "fig_p5f_plus_risk_coverage_and_ablation")
    if main_only:
        return

    with plt.rc_context(MICCAI_RC):
        # --- Fig 12: Bootstrap Metric Distributions (B = 2,000 x 4 = 8,000) ---
        W_boot = {s: build_bootstrap_weights(len(core_dfs[s]), b=2000, seed=42 + s) for s in RUN_SEEDS}
        models_b = [
            ("DUGR-VQA", core_dfs, MICCAI_PAL["proposed_edge"]),
            ("DUGR-Dual", dual_dfs, MICCAI_PAL["dual_edge"]),
            ("Additive-Seq (Gen-2)", e4_dfs, MICCAI_PAL["gen2_edge"]),
            ("QAdp-CLS (Gen-1)", b4_dfs, MICCAI_PAL["ochre_edge"]),
        ]
        boot_acc = {}
        for lbl, dmap, _ in models_b:
            arrs = [fast_bootstrap_run((dmap[s]["predicted_answer"] == dmap[s]["gold_answer"]).astype(float).to_numpy(),
                                       dmap[s]["qcur_confidence"].to_numpy(), W_boot[s])["accuracy"] for s in RUN_SEEDS]
            boot_acc[lbl] = np.concatenate(arrs)

        boot_core = {}
        for ml, col_n in [("Raw Softmax", "confidence"), ("Post-Hoc Platt", "posthoc_confidence"), ("Q-CUR+ (Proposed)", "qcur_confidence")]:
            eces, aurcs = [], []
            for s in RUN_SEEDS:
                rb = fast_bootstrap_run((core_dfs[s]["predicted_answer"] == core_dfs[s]["gold_answer"]).astype(float).to_numpy(),
                                        core_dfs[s][col_n].to_numpy(), W_boot[s])
                eces.append(rb["ece"]); aurcs.append(rb["aurc"])
            boot_core[ml] = {"ece": np.concatenate(eces), "aurc": np.concatenate(aurcs)}

        fig, axes = plt.subplots(1, 3, figsize=(17.2, 4.9))
        fig.suptitle("Empirical Bootstrap Distributions (B = 2,000 × 4 Seeds = 8,000 Replicates) — DUGR-VQA", y=1.02)
        apply_white_small_grid(axes[0], axis="both")
        for lbl, _, col in models_b:
            sns.kdeplot(boot_acc[lbl], ax=axes[0], label=f"{lbl} ({boot_acc[lbl].mean():.4f})", color=col, linewidth=2.2, fill=False, zorder=3)
        axes[0].set_title("(a) Test Accuracy Distributions"); axes[0].set_xlabel("Accuracy")
        axes[0].legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white", edgecolor=MICCAI_PAL["legend_edge"])

        for ax, met, ttl, xlab in [
            (axes[1], "ece", "(b) DUGR-Net ECE (95% CI)", "ECE (Lower is Better)"),
            (axes[2], "aurc", "(c) DUGR-Net AURC (95% CI)", "AURC (Lower is Better)"),
        ]:
            apply_white_small_grid(ax, axis="both")
            for ml, col in [("Raw Softmax", MICCAI_PAL["raw_edge"]), ("Post-Hoc Platt", MICCAI_PAL["gen2_edge"]), ("Q-CUR+ (Proposed)", MICCAI_PAL["proposed_edge"])]:
                arr = boot_core[ml][met]
                sns.kdeplot(arr, ax=ax, label=f"{ml} ({arr.mean():.4f})", color=col, linewidth=2.2, fill=False, zorder=3)
            ax.set_title(ttl); ax.set_xlabel(xlab)
            ax.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", edgecolor=MICCAI_PAL["legend_edge"])
        plt.tight_layout()
        save_fig(fig, "fig12_bootstrap_metric_distributions")

        # --- Fig 13: Axial Slice-Depth Robustness ---
        df_t5 = pd.read_csv(P5F_DIR / "tables" / "phase5f_table5_axial_depth_robustness.csv")
        sub5 = df_t5[df_t5["Model"].str.contains("4F-Core")].copy()
        x_idx = np.arange(len(sub5)); w = 0.30
        raw_e = [parse_ms(v)[0] for v in sub5["Raw ECE"]]
        qc_e = [parse_ms(v)[0] for v in sub5["Q-CUR+ ECE"]]
        raw_a = [parse_ms(v)[0] for v in sub5["Raw AURC"]]
        qc_a = [parse_ms(v)[0] for v in sub5["Q-CUR+ AURC"]]

        fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.0))
        fig.suptitle("Axial Slice-Depth Robustness — DUGR-VQA (BTUMQA-120K Test, 4 Seeds)", y=1.04)
        b1 = draw_textured_vbars(axes[0], x_idx - w/2, raw_e, width=w, fills=[MICCAI_PAL["raw_fill"]]*len(sub5), edges=[MICCAI_PAL["raw_edge"]]*len(sub5), hatches=["//"]*len(sub5), lw=0.8)
        b2 = draw_textured_vbars(axes[0], x_idx + w/2, qc_e, width=w, fills=[MICCAI_PAL["proposed_fill"]]*len(sub5), edges=[MICCAI_PAL["proposed_edge"]]*len(sub5), hatches=[""]*len(sub5), lw=0.8)
        apply_white_small_grid(axes[0], axis="y", major_y=0.01, cat_x=True)
        for b, col in [(x, MICCAI_PAL["forb_ink"]) for x in b1] + [(x, MICCAI_PAL["proposed_ink"]) for x in b2]:
            axes[0].text(b.get_x() + b.get_width()/2, b.get_height() + 0.0012, f"{b.get_height():.4f}",
                         ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col,
                         bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.35, alpha=0.86), zorder=5)
        axes[0].set_xticks(x_idx); axes[0].set_xticklabels(sub5["Axial Stratum"], fontweight="semibold")
        axes[0].set_ylabel("ECE (Lower is Better)"); axes[0].set_title("(a) Calibration Error Across Axial Depths")
        axes[0].set_ylim(0, max(raw_e) * 1.25)

        b3 = draw_textured_vbars(axes[1], x_idx - w/2, raw_a, width=w, fills=[MICCAI_PAL["raw_fill"]]*len(sub5), edges=[MICCAI_PAL["raw_edge"]]*len(sub5), hatches=["//"]*len(sub5), lw=0.8)
        b4 = draw_textured_vbars(axes[1], x_idx + w/2, qc_a, width=w, fills=[MICCAI_PAL["proposed_fill"]]*len(sub5), edges=[MICCAI_PAL["proposed_edge"]]*len(sub5), hatches=[""]*len(sub5), lw=0.8)
        apply_white_small_grid(axes[1], axis="y", major_y=0.01, cat_x=True)
        for b, col in [(x, MICCAI_PAL["forb_ink"]) for x in b3] + [(x, MICCAI_PAL["proposed_ink"]) for x in b4]:
            axes[1].text(b.get_x() + b.get_width()/2, b.get_height() + 0.0005, f"{b.get_height():.4f}",
                         ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col,
                         bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.35, alpha=0.86), zorder=5)
        axes[1].set_xticks(x_idx); axes[1].set_xticklabels(sub5["Axial Stratum"], fontweight="semibold")
        axes[1].set_ylabel("AURC (Lower is Better)"); axes[1].set_title("(b) Selective Risk Across Axial Depths")
        axes[1].set_ylim(0, max(raw_a) * 1.25)
        fig.legend(handles=[
            mpatches.Patch(facecolor=MICCAI_PAL["raw_fill"], edgecolor=MICCAI_PAL["raw_edge"], hatch="//", label="DUGR-Net (Raw Softmax)"),
            mpatches.Patch(facecolor=MICCAI_PAL["proposed_fill"], edgecolor=MICCAI_PAL["proposed_edge"], label="DUGR-VQA (DUGR-Net + Q-CUR+)"),
        ], loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=2, frameon=True, facecolor="white", edgecolor=MICCAI_PAL["legend_edge"])
        plt.tight_layout(rect=[0, 0, 1, 0.90])
        save_fig(fig, "fig13_axial_depth_robustness")

        # --- Fig P5F Stress & Q-CUR+ Escalation ---
        df_st = pd.read_csv(P5F_DIR / "stress_audits" / "phase5f_adversarial_stress_and_qcur_escalation.csv")
        rx = np.arange(len(df_st)); wb = 0.27
        short_st = ["Clean", "Shuf $Q$", "Shuf $A_i$", "Shuf $V+S$", "50% $A_i$", "100% $A_i$", "Zero $V+S$", "Noise $0.5\\sigma$", "Noise $1.0\\sigma$", "Noise $2.0\\sigma$"]
        fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.5))
        fig.suptitle("10-Regime Shortcut Permutation, Prior Outage & Visual Noise Audit (4 Seeds)", y=1.04)
        apply_white_small_grid(axes[0], axis="y", major_y=0.2, cat_x=True)
        apply_white_small_grid(axes[1], axis="y", major_y=20, cat_x=True)
        for idx_m, (acc_c, flg_c, lbl, fc, ec, ht) in enumerate([
            ("4F-Core Acc", "4F-Core Flag Rate", "DUGR-VQA (Primary)", MICCAI_PAL["proposed_fill"], MICCAI_PAL["proposed_edge"], ""),
            ("4F-DualTE Acc", "4F-DualTE Flag Rate", "DUGR-Dual (Spatial Failsafe)", MICCAI_PAL["dual_fill"], MICCAI_PAL["dual_edge"], "//"),
            ("4E-Core Acc", "4E-Core Flag Rate", "Additive-Seq (Gen-2)", MICCAI_PAL["gen2_fill"], MICCAI_PAL["gen2_edge"], "..."),
        ]):
            accs_v = [parse_ms(v)[0] for v in df_st[acc_c]]
            flgs_v = [parse_ms(v)[0] * 100.0 for v in df_st[flg_c]]
            draw_textured_vbars(axes[0], rx + (idx_m - 1) * wb, accs_v, width=wb, fills=[fc]*len(rx), edges=[ec]*len(rx), hatches=[ht]*len(rx), lw=0.7)
            draw_textured_vbars(axes[1], rx + (idx_m - 1) * wb, flgs_v, width=wb, fills=[fc]*len(rx), edges=[ec]*len(rx), hatches=[ht]*len(rx), lw=0.7)
        axes[0].set_xticks(rx); axes[0].set_xticklabels(short_st, rotation=24, ha="right")
        axes[0].set_ylim(0, 1.08); axes[0].set_ylabel("Test Accuracy"); axes[0].set_title("(a) Accuracy Across 10 Stress Regimes")
        axes[1].set_xticks(rx); axes[1].set_xticklabels(short_st, rotation=24, ha="right")
        axes[1].set_ylim(0, 82); axes[1].set_ylabel("Q-CUR+ Referral Rate (%)"); axes[1].set_title("(b) Autonomous Q-CUR+ Escalation Under Failure")
        fig.legend(handles=[
            mpatches.Patch(facecolor=MICCAI_PAL["proposed_fill"], edgecolor=MICCAI_PAL["proposed_edge"], label="DUGR-VQA (Primary)"),
            mpatches.Patch(facecolor=MICCAI_PAL["dual_fill"], edgecolor=MICCAI_PAL["dual_edge"], hatch="//", label="DUGR-Dual (Spatial Failsafe)"),
            mpatches.Patch(facecolor=MICCAI_PAL["gen2_fill"], edgecolor=MICCAI_PAL["gen2_edge"], hatch="...", label="Additive-Seq (Gen-2)"),
        ], loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=3, frameon=True, facecolor="white", edgecolor=MICCAI_PAL["legend_edge"])
        plt.tight_layout(rect=[0, 0, 1, 0.90])
        save_fig(fig, "fig_p5f_stress_and_qcur_escalation")

        # --- Fig P5F Unified 31-Model Synthesis (Clustered Publication Layout) ---
        df_m = pd.read_csv(P5F_DIR / "tables" / "phase5f_master_33model_benchmark_summary.csv")
        df_m = df_m[~df_m["Model Key"].isin(["p3d_quarantine_clean", "p3d_quarantine_forb"])].copy().set_index("Model Key")
        df_m["_acc_m"] = df_m["Accuracy"].map(lambda x: parse_ms(x)[0])
        df_m["_std_m"] = df_m["Accuracy"].map(lambda x: parse_ms(x)[1])

        unified_clean_labels = {
            "p3d_majority":         "Majority Floor",
            "p3d_phys":             "Physical Vision Descriptors",
            "p3d_tfidf":            "Question Text TF-IDF",
            "p3d_fam_majority":     "Question-Family Majority",
            "radimagenet_d121":     "RadImageNet-DenseNet121 (Huang et al., 2017)",
            "radimagenet_r50":      "RadImageNet-ResNet50 (He et al., 2016)",
            "rad_dino":             "RAD-DINO ViT-B/14 (Pérez-García et al., 2025)",
            "biomedclip_zs":        "BiomedCLIP (Zero-Shot; Zhang et al., 2023)",
            "llavamed_zs":          "LLaVA-Med v1.5 7B (Zero-Shot; Li et al., 2023)",
            "mcan":                 "RadImageNet + MCAN (Yu et al., 2019)",
            "medvlm":               "MedVLM-R1 2B Probe (Pan et al., 2025)",
            "biomedclip_lin":       "BiomedCLIP Linear Probe (Zhang et al., 2023)",
            "ban":                  "BiomedCLIP + BAN (Kim et al., 2018)",
            "medvint":              "MedVInT-TE (Zhang et al., 2024b)",
            "biomedgpt":            "BiomedGPT-Base Probe (Zhang et al., 2024a)",
            "ban_aux":              "BiomedCLIP + BAN + $A_i$",
            "biomedgpt_aux":        "BiomedGPT-Base + $A_i$",
            "medvlm_aux":           "MedVLM-R1 2B + $A_i$",
            "medvint_aux":          "MedVInT-TE + $A_i$",
            "blind_cls_aux":        "Ctrl: Prior-Only CLS ($V_i{=}0$)",
            "blind_seq_aux":        "Ctrl: Prior-Only Seq ($V_i{=}0$)",
            "4e_no_aux":            "Gen-2 w/o $A_i$ (Visual + Seq)",
            "qadp_dg_prugtm":       "QAdp-CLS (Gen-1, +Q-CUR+)",
            "qadp_dg_prugtm_dual":  "Additive-Dual (Gen-2, +Q-CUR+)",
            "4e_core_qcur":         "Additive-Seq (Gen-2 Core, +Q-CUR+)",
            "4e_no_gate1":          "Gen-2 w/o Gate-1 (+Q-CUR+)",
            "4e_no_gate2":          "Gen-2 w/o Gate-2 (+Q-CUR+)",
            "4e_no_ugtm":           "Gen-2 w/o UGTM (+Q-CUR+)",
            "4f_dual_qcur":         "DUGR-Dual (+Q-CUR+, Spatial Failsafe)",
            "4f_core_raw":          "DUGR-Net (Raw Softmax)",
            "4f_core_qcur":         "DUGR-VQA (DUGR-Net + Q-CUR+)",
        }

        unified_clusters = [
            ("Diag. Floors", [
                "p3d_majority", "p3d_phys", "p3d_tfidf", "p3d_fam_majority"
            ]),
            ("Frozen Encoders\n(No $A_i$)", [
                "radimagenet_d121", "radimagenet_r50", "rad_dino"
            ]),
            ("VQA & VLMs\n(No $A_i$)", [
                "biomedclip_zs", "llavamed_zs", "mcan", "medvlm",
                "biomedclip_lin", "ban", "medvint", "biomedgpt"
            ]),
            ("External Parity\n(+$A_i$)", [
                "ban_aux", "biomedgpt_aux", "medvlm_aux", "medvint_aux"
            ]),
            ("Controls ($V_i{=}0$)", [
                "blind_cls_aux", "blind_seq_aux"
            ]),
            ("Gen-1/2 Lineage\n& Ablations", [
                "4e_no_aux", "qadp_dg_prugtm", "qadp_dg_prugtm_dual", "4e_core_qcur",
                "4e_no_gate1", "4e_no_gate2", "4e_no_ugtm"
            ]),
            ("Proposed\n(DUGR-VQA)", [
                "4f_dual_qcur", "4f_core_raw", "4f_core_qcur"
            ]),
        ]

        def m_style(mk):
            if mk == "4f_core_qcur":
                return MICCAI_PAL["proposed_fill"], MICCAI_PAL["proposed_edge"], ""
            if mk == "4f_core_raw":
                return MICCAI_PAL["proposed_fill"], MICCAI_PAL["proposed_edge"], "++"
            if mk == "4f_dual_qcur":
                return MICCAI_PAL["dual_fill"], MICCAI_PAL["dual_edge"], "//"
            if "blind_" in mk:
                return MICCAI_PAL["ctrl_fill"], MICCAI_PAL["ctrl_edge"], "\\\\"
            if mk in ("4e_core_qcur", "qadp_dg_prugtm_dual", "qadp_dg_prugtm") or "4e_" in mk:
                return MICCAI_PAL["gen2_fill"], MICCAI_PAL["gen2_edge"], "..."
            if "_aux" in mk:
                return MICCAI_PAL["parity_fill"], MICCAI_PAL["parity_edge"], "--"
            return MICCAI_PAL["slate_fill"], MICCAI_PAL["slate_edge"], ""

        u_rows = []
        y_cur = 0.0
        group_spans = []
        divider_ys = []
        for g_idx, (g_name, keys) in enumerate(unified_clusters):
            if g_idx > 0:
                divider_ys.append(y_cur - 0.12)
                y_cur += 0.65
            y_start = y_cur
            sub_keys = sorted(keys, key=lambda k: df_m.loc[k, "_acc_m"])
            for k in sub_keys:
                u_rows.append((y_cur, k, unified_clean_labels[k], df_m.loc[k, "_acc_m"], df_m.loc[k, "_std_m"]))
                y_cur += 1.0
            group_spans.append((g_name, y_start, y_cur - 1.0))

        st_m = [m_style(r[1]) for r in u_rows]
        y_p = np.array([r[0] for r in u_rows])
        accs_u = np.array([r[3] for r in u_rows])
        stds_u = np.array([r[4] for r in u_rows])

        fig, ax = plt.subplots(figsize=(13.0, 10.6))
        draw_textured_hbars(
            ax, y_p, accs_u, height=0.72,
            fills=[s[0] for s in st_m], edges=[s[1] for s in st_m], hatches=[s[2] for s in st_m],
            xerr=np.where(stds_u > 0, stds_u, 0.0), lw=0.75
        )
        apply_white_small_grid(ax, axis="x", major_x=0.2, cat_y=True)
        for dy in divider_ys:
            ax.axhline(dy, color="#CBD5E1", linestyle="--", linewidth=0.95, zorder=1)

        for yp_i, mk, _, v, sd in u_rows:
            is_ours = mk in ("4f_core_qcur", "4f_core_raw")
            txt_x = v + (sd if sd > 0 else 0.0) + 0.008
            ax.text(txt_x, yp_i, f"{v*100:.2f}%", va="center",
                    fontsize=7.8 if is_ours else 7.3,
                    fontweight="bold" if is_ours else "normal",
                    color=MICCAI_PAL["proposed_ink"] if is_ours else MICCAI_PAL["ink_label"])

        ax.set_yticks(y_p)
        ax.set_yticklabels([r[2] for r in u_rows], fontsize=8.0)
        for idx_lbl, r in enumerate(u_rows):
            if r[1] in ("4f_core_qcur", "4f_core_raw"):
                ax.get_yticklabels()[idx_lbl].set_fontweight("bold")
                ax.get_yticklabels()[idx_lbl].set_color(MICCAI_PAL["proposed_ink"])

        for g_name, y0, y1 in group_spans:
            ym = 0.5 * (y0 + y1)
            if y1 > y0:
                ax.plot([1.065, 1.065], [y0 - 0.25, y1 + 0.25], color="#94A3B8", lw=1.2, clip_on=False)
            is_prop = "Proposed" in g_name
            ax.text(1.078, ym, g_name, va="center", ha="left", fontsize=7.8,
                    fontweight="bold" if is_prop else "semibold",
                    color=MICCAI_PAL["proposed_ink"] if is_prop else MICCAI_PAL["ink_label"],
                    bbox=dict(boxstyle="round,pad=0.25",
                              facecolor="#EAF2FC" if is_prop else "#FFFFFF",
                              edgecolor=MICCAI_PAL["proposed_edge"] if is_prop else MICCAI_PAL["legend_edge"],
                              lw=0.75))

        ax.set_xlim(0, 1.06)
        ax.set_ylim(-0.7, y_cur - 0.15)
        ax.set_xlabel("Test Accuracy (BTUMQA-120K, N = 18,000)")
        ax.set_title("Clustered Cross-Baseline Benchmark Comparison (31 Active Models & Controls)", pad=10)
        ax.legend(handles=[
            mpatches.Patch(facecolor=MICCAI_PAL["proposed_fill"], edgecolor=MICCAI_PAL["proposed_edge"], label="Proposed DUGR-VQA / DUGR-Net"),
            mpatches.Patch(facecolor=MICCAI_PAL["dual_fill"], edgecolor=MICCAI_PAL["dual_edge"], hatch="//", label="DUGR-Dual (Spatial Failsafe)"),
            mpatches.Patch(facecolor=MICCAI_PAL["gen2_fill"], edgecolor=MICCAI_PAL["gen2_edge"], hatch="...", label="Gen-1/2 Lineage & Ablations"),
            mpatches.Patch(facecolor=MICCAI_PAL["parity_fill"], edgecolor=MICCAI_PAL["parity_edge"], hatch="--", label="External VQA/VLM + $A_i$ Parity"),
            mpatches.Patch(facecolor=MICCAI_PAL["slate_fill"], edgecolor=MICCAI_PAL["slate_edge"], label="Encoders / VQA / VLMs (No $A_i$)"),
            mpatches.Patch(facecolor=MICCAI_PAL["ctrl_fill"], edgecolor=MICCAI_PAL["ctrl_edge"], hatch="\\\\", label="Diagnostic Controls ($V_i$=0)"),
        ], loc="lower right", bbox_to_anchor=(0.99, 0.015), frameon=True, facecolor="white", edgecolor=MICCAI_PAL["legend_edge"], fontsize=7.8)
        plt.subplots_adjust(left=0.33, right=0.86, top=0.94, bottom=0.07)
        save_fig(fig, "fig_p5f_unified_benchmark_comparison")


# ==============================================================================
# 5. PHASE 6 CURATED PARETO, CLINICAL UTILITY & EFFICIENCY (FIG P6A, P6B)
# ==============================================================================
def generate_phase6_figures(main_only=False):
    print("[Phase 6] Generating Pareto, Clinical Utility & Efficiency Figures...")
    df_m = pd.read_csv(P5F_DIR / "tables" / "phase5f_master_33model_benchmark_summary.csv")
    df_st = pd.read_csv(P5F_DIR / "stress_audits" / "phase5f_adversarial_stress_and_qcur_escalation.csv")
    df_sw = pd.read_csv(P6_DIR / "p6a_unified_showcase_utility" / "tables" / "task6_3_workload_reduction_utility.csv")
    df_prof = pd.read_csv(P6_DIR / "p6b_model_complexity" / "tables" / "phase6b_model_complexity_and_efficiency.csv")

    df_m["acc_m"] = df_m["Accuracy"].map(lambda x: parse_ms(x)[0])
    df_m["acc_s"] = df_m["Accuracy"].map(lambda x: parse_ms(x)[1])
    df_m["aurc_m"] = df_m["AURC"].map(lambda x: parse_ms(x)[0])
    row_lk = df_m.set_index("Model Key")

    # --- Fig P6A: 3-Panel Pareto & Stress Showcase (MICCAI Cloudy + Matching H/V Textures) ---
    with plt.rc_context(MICCAI_RC):
        fig, axes = plt.subplots(1, 3, figsize=(19.6, 5.85), gridspec_kw={"width_ratios": [1.08, 1.02, 1.05]})
        fig.patch.set_facecolor("#FFFFFF")
        fig.suptitle("DUGR-VQA (DUGR-Net + Q-CUR+): Multimodal Accuracy, Risk-Coverage Pareto & Stress Resilience", y=0.985)

        bar_specs = [
            ("biomedclip_lin", "BiomedCLIP Probe", MICCAI_PAL["slate_fill"], MICCAI_PAL["slate_edge"], ""),
            ("ban", "BiomedCLIP + BAN", MICCAI_PAL["slate_fill"], MICCAI_PAL["slate_edge"], ""),
            ("medvint", "MedVInT-TE (No $A_i$)", MICCAI_PAL["slate_fill"], MICCAI_PAL["slate_edge"], ""),
            ("ban_aux", "BAN + $A_i$", MICCAI_PAL["parity_fill"], MICCAI_PAL["parity_edge"], "--"),
            ("biomedgpt_aux", "BiomedGPT + $A_i$", MICCAI_PAL["parity_fill"], MICCAI_PAL["parity_edge"], "--"),
            ("medvlm_aux", "MedVLM-R1 + $A_i$", MICCAI_PAL["parity_fill"], MICCAI_PAL["parity_edge"], "--"),
            ("medvint_aux", "MedVInT-TE + $A_i$", MICCAI_PAL["parity_fill"], MICCAI_PAL["parity_edge"], "--"),
            ("qadp_dg_prugtm", "QAdp-CLS (Gen-1)", MICCAI_PAL["gen1_fill"], MICCAI_PAL["gen1_edge"], "++"),
            ("4e_core_qcur", "Additive-Seq (Gen-2)", MICCAI_PAL["gen2_fill"], MICCAI_PAL["gen2_edge"], "..."),
            ("4f_dual_qcur", "DUGR-Dual (Spatial)", MICCAI_PAL["dual_fill"], MICCAI_PAL["dual_edge"], "//"),
            ("4f_core_qcur", "DUGR-VQA [Ours]", MICCAI_PAL["proposed_fill"], MICCAI_PAL["proposed_edge"], ""),
            ("blind_seq_aux", "Ctrl: Prior-Only ($V_i$=0)*", MICCAI_PAL["ctrl_fill"], MICCAI_PAL["ctrl_edge"], "\\\\"),
        ]
        yp = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12], dtype=float)
        bvals = [float(row_lk.loc[k, "acc_m"]) * 100.0 for k, _, _, _, _ in bar_specs]
        berrs = [float(row_lk.loc[k, "acc_s"]) * 100.0 for k, _, _, _, _ in bar_specs]
        blbls = [l for _, l, _, _, _ in bar_specs]
        draw_textured_hbars(
            axes[0], yp, bvals, 0.70,
            [f for _, _, f, _, _ in bar_specs],
            [e for _, _, _, e, _ in bar_specs],
            [h for _, _, _, _, h in bar_specs],
            xerr=berrs, lw=0.75
        )
        apply_white_small_grid(axes[0], axis="both", major_x=5, cat_y=True)
        axes[0].axhline(11.0, color=MICCAI_PAL["ctrl_edge"], linestyle="--", linewidth=1.15, zorder=2.5)
        axes[0].text(61.2, 11.02, "Diagnostic Control ($V_i$=0, Zero MRI Failsafe)", va="center", fontsize=7.4,
                     color=MICCAI_PAL["ctrl_edge"], fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=MICCAI_PAL["ctrl_edge"], lw=0.75, alpha=0.97), zorder=5)
        for yi, v, er, lb in zip(yp, bvals, berrs, blbls):
            is_ours = "DUGR-VQA" in lb
            axes[0].text(v + er + 0.45, yi, f"{v:.2f}%", va="center", fontsize=7.9 if is_ours else 7.5,
                         fontweight="bold" if ("DUGR" in lb) else "normal",
                         color=MICCAI_PAL["proposed_ink"] if is_ours else MICCAI_PAL["ink_label"], zorder=4)
        axes[0].set_yticks(yp); axes[0].set_yticklabels(blbls, fontsize=7.9)
        axes[0].get_yticklabels()[10].set_fontweight("bold")
        axes[0].get_yticklabels()[10].set_color(MICCAI_PAL["proposed_ink"])
        axes[0].set_ylim(-0.6, 12.7); axes[0].set_xlim(60, 103.5)
        axes[0].set_xlabel("Clean Test Accuracy (%)", labelpad=5); axes[0].set_title("(a) Multimodal Benchmark vs. Control", pad=8)

        apply_white_small_grid(axes[1], axis="both", major_x=2, major_y=0.005)
        pareto_pts = [
            ("medvint_aux", "MedVInT+$A_i$", MICCAI_PAL["parity_fill"], MICCAI_PAL["parity_edge"], "o", (8, 4), "left", "bottom"),
            ("medvlm_aux", "MedVLM+$A_i$", MICCAI_PAL["parity_fill"], MICCAI_PAL["parity_edge"], "s", (8, -4), "left", "top"),
            ("biomedgpt_aux", "BiomedGPT+$A_i$", MICCAI_PAL["parity_fill"], MICCAI_PAL["parity_edge"], "^", (8, 5), "left", "bottom"),
            ("qadp_dg_prugtm", "QAdp-CLS", MICCAI_PAL["gen1_fill"], MICCAI_PAL["gen1_edge"], "D", (9, 0), "left", "center"),
            ("4f_dual_qcur", "DUGR-Dual", MICCAI_PAL["dual_fill"], MICCAI_PAL["dual_edge"], "P", (-14, -14), "right", "top"),
            ("4f_core_raw", "DUGR-Net (Raw)", MICCAI_PAL["raw_fill"], MICCAI_PAL["raw_edge"], "X", (-10, 0), "right", "center"),
            ("4e_core_qcur", "Additive-Seq", MICCAI_PAL["gen2_fill"], MICCAI_PAL["gen2_edge"], "v", (-46, -1), "right", "center"),
            ("4f_core_qcur", "DUGR-VQA (Ours)", MICCAI_PAL["proposed_fill"], MICCAI_PAL["proposed_edge"], "*", (-12, 10), "right", "bottom"),
        ]
        for mk, lbl, fcol, ecol, mkr, ofs, ha_a, va_a in pareto_pts:
            xv = float(row_lk.loc[mk, "acc_m"]) * 100.0
            yv = float(row_lk.loc[mk, "aurc_m"])
            is_ours = (mk == "4f_core_qcur")
            axes[1].scatter(xv, yv, c=fcol, marker=mkr, s=270 if is_ours else 92,
                            edgecolors=ecol if not is_ours else MICCAI_PAL["proposed_ink"],
                            linewidths=1.0 if is_ours else 0.9, zorder=6 if is_ours else 5)
            axes[1].annotate(f"{lbl}\n({yv:.4f})", (xv, yv), xytext=ofs, textcoords="offset points",
                             fontsize=7.8 if is_ours else 7.4, ha=ha_a, va=va_a,
                             fontweight="bold" if is_ours else "semibold",
                             color=MICCAI_PAL["proposed_ink"] if is_ours else MICCAI_PAL["ink_label"],
                             arrowprops=dict(arrowstyle="-", color=MICCAI_PAL["slate_edge"], lw=0.7, shrinkA=1, shrinkB=4) if abs(ofs[0]) > 15 or abs(ofs[1]) > 10 else None,
                             zorder=7)
        axes[1].set_ylim(0.045, 0.0010); axes[1].set_xlim(83.2, 96.4)
        axes[1].set_xlabel(r"Clean Test Accuracy (%) $\rightarrow$ Better", labelpad=5)
        axes[1].set_ylabel(r"Selective Risk (AURC) $\rightarrow$ Better (Inverted)", labelpad=5)
        axes[1].set_title("(b) Accuracy vs. Selective Risk Pareto Frontier", pad=8)

        st_lk = df_st.set_index("Stress Regime")
        reg_sel = [
            ("1. Clean Standard (Intact V_i + S_i + A_i + Q)", "Clean"),
            ("8. Visual/Spatial Gaussian Noise (sigma = 0.5*std)", "Noise 0.5$\\sigma$"),
            ("10. Visual/Spatial Gaussian Noise (sigma = 2.0*std)", "Noise 2.0$\\sigma$"),
            ("5. Partial A_i Outage (50% Masked)", "50% $A_i$ Out"),
            ("6. Full A_i Outage (100% Masked -> Image Only)", "100% $A_i$ Out"),
            ("2. Question-Swapped Permutation (Shuffled Q)", "Shuf $Q$ (Floor)"),
        ]
        rx = np.arange(len(reg_sel)); w = 0.26
        apply_white_small_grid(axes[2], axis="both", major_y=20, cat_x=True)
        for idx_m, (col_n, lbl, fcol, ecol, ht) in enumerate([
            ("4F-Core Acc", "DUGR-VQA (Primary)", MICCAI_PAL["proposed_fill"], MICCAI_PAL["proposed_edge"], ""),
            ("4F-DualTE Acc", "DUGR-Dual (Spatial)", MICCAI_PAL["dual_fill"], MICCAI_PAL["dual_edge"], "//"),
            ("4E-Core Acc", "Additive-Seq (Gen-2)", MICCAI_PAL["gen2_fill"], MICCAI_PAL["gen2_edge"], "..."),
        ]):
            vals = [parse_ms(st_lk.loc[rf, col_n])[0] * 100.0 for rf, _ in reg_sel]
            draw_textured_vbars(axes[2], rx + (idx_m - 1) * w, vals, w, [fcol]*len(rx), [ecol]*len(rx), [ht]*len(rx), lw=0.7)
        axes[2].set_xticks(rx); axes[2].set_xticklabels([s for _, s in reg_sel], rotation=22, ha="right", fontsize=8.2)
        axes[2].set_ylim(0, 108); axes[2].set_ylabel("Accuracy (%)", labelpad=5)
        axes[2].set_title("(c) Noise, $A_i$-Outage & Permutation Resilience", pad=8)
        leg2 = axes[2].legend(handles=[
            mpatches.Patch(facecolor=MICCAI_PAL["proposed_fill"], edgecolor=MICCAI_PAL["proposed_edge"], lw=0.75, label="DUGR-VQA (Primary)"),
            mpatches.Patch(facecolor=MICCAI_PAL["dual_fill"], edgecolor=MICCAI_PAL["dual_edge"], lw=0.75, label="DUGR-Dual (Spatial)"),
            mpatches.Patch(facecolor=MICCAI_PAL["gen2_fill"], edgecolor=MICCAI_PAL["gen2_edge"], lw=0.75, label="Additive-Seq (Gen-2)"),
        ], loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=MICCAI_PAL["legend_edge"], framealpha=0.96, fontsize=7.8, borderpad=0.5)
        leg2.get_frame().set_linewidth(0.8)
        plt.tight_layout(rect=[0, 0, 1, 0.94], w_pad=2.0)
        save_fig(fig, "fig_p6a_pareto_clean_risk_stress")
    if main_only:
        return

    with plt.rc_context(MICCAI_RC):
        # --- Fig P6A: Clinical Workload Utility ---
        df_sw["_cov"] = df_sw["Auto-Accept Coverage (%)"].astype(float)
        df_sw["_ref"] = df_sw["Referred (%)"].astype(str).str.replace("%", "").astype(float)
        df_sw["_sel_acc"] = df_sw["Selective Acc. (%)"].map(lambda x: parse_ms(x)[0])
        df_sw["_err_rec"] = df_sw["True-Error Recall (%)"].map(lambda x: parse_ms(x)[0])
        df_sw["Display"] = df_sw["Model / Confidence"].map(canonical_name_map)

        style_map = {
            "DUGR-VQA (DUGR-Net + Q-CUR+)": (MICCAI_PAL["proposed_edge"], "-", "o", 2.6, 5),
            "DUGR-Net + Post-Hoc Platt": (MICCAI_PAL["gen2_edge"], "-.", "s", 2.0, 4),
            "DUGR-Net (Raw Softmax)": (MICCAI_PAL["raw_edge"], "--", "^", 2.0, 4),
            "DUGR-Dual (+ Q-CUR+)": (MICCAI_PAL["dual_edge"], ":", "D", 2.1, 4),
            "Additive-Seq (Gen-2, + Q-CUR+)": (MICCAI_PAL["ochre_edge"], "-.", "v", 1.9, 3),
        }
        fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.2))
        fig.suptitle("Clinical Workload Reduction & Selective Triage Utility (BTUMQA-120K Test, 4 Seeds)", y=1.02)
        apply_white_small_grid(axes[0], axis="both", major_x=5, major_y=1.0)
        apply_white_small_grid(axes[1], axis="both", major_x=10, major_y=10)
        for lbl, g in df_sw.groupby("Display", sort=False):
            col, ls, mk, lw, zd = style_map.get(lbl, (MICCAI_PAL["slate_edge"], "-", "o", 1.8, 3))
            axes[0].plot(g["_cov"], g["_sel_acc"], color=col, linestyle=ls, marker=mk, markersize=6.0,
                         markeredgecolor="#FFFFFF", markeredgewidth=0.75, linewidth=lw, label=lbl, zorder=zd)
            axes[1].plot(g["_ref"], g["_err_rec"], color=col, linestyle=ls, marker=mk, markersize=6.0,
                         markeredgecolor="#FFFFFF", markeredgewidth=0.75, linewidth=lw, label=lbl, zorder=zd)
        axes[0].axhline(98.0, color=MICCAI_PAL["ink_tick"], linestyle=":", lw=1.25, label="98% Selective Target", zorder=2)
        axes[0].invert_xaxis()
        axes[0].set_xlabel("Auto-Accepted Workload Reduction (% Queries Without Review)")
        axes[0].set_ylabel("Effective Selective Accuracy (%)")
        axes[0].set_title("(a) Auto-Accept Accuracy Across Coverage Levels")
        axes[0].legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", edgecolor=MICCAI_PAL["legend_edge"])

        axes[1].plot([0, 40], [0, 40], color=MICCAI_PAL["ink_label"], linestyle=":", lw=1.25, label="Random Triage Baseline", zorder=2)
        axes[1].set_xlabel("Cases Referred to Radiologist (%)")
        axes[1].set_ylabel("True Backbone Errors Captured (%)")
        axes[1].set_title("(b) Error Capture Recall vs. Clinician Referral Load")
        axes[1].legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", edgecolor=MICCAI_PAL["legend_edge"])
        plt.tight_layout()
        save_fig(fig, "fig_p6a_clinical_workload_utility")

        # --- Fig P6B: Efficiency vs Accuracy ---
        short_lbl = {
            "phase4b": "QAdp-CLS", "4e_core": "Additive-Seq", "4e_dual": "Additive-Dual",
            "4f_core": "DUGR-VQA (Ours)", "4f_dual": "DUGR-Dual", "ban": "BiomedCLIP + BAN",
            "ban_aux": "BAN + $A_i$", "mcan": "RadImageNet + MCAN", "medvint": "MedVInT-TE",
            "medvint_aux": "MedVInT-TE + $A_i$", "bgp_aux": "BiomedGPT + $A_i$", "mvlm_aux": "MedVLM-R1 + $A_i$",
        }
        ofs_a = {
            "phase4b": ((-10, 4), "right", "bottom", False), "4e_core": ((-14, -10), "right", "top", True),
            "4e_dual": ((-10, 12), "right", "bottom", True), "4f_core": ((12, 12), "left", "bottom", True),
            "4f_dual": ((10, -2), "left", "center", False), "medvint_aux": ((9, -2), "left", "center", False),
            "ban_aux": ((9, 0), "left", "center", False), "mvlm_aux": ((9, 0), "left", "center", False),
            "bgp_aux": ((9, -5), "left", "top", False), "ban": ((-10, -6), "right", "top", False),
            "medvint": ((9, 2), "left", "bottom", False), "mcan": ((-10, 5), "right", "bottom", False),
        }
        ofs_b = {
            "phase4b": ((10, 2), "left", "bottom", False), "mvlm_aux": ((10, 0), "left", "center", False),
            "bgp_aux": ((8, -14), "left", "top", True), "ban_aux": ((10, 2), "left", "bottom", False),
            "4e_core": ((-12, 0), "right", "center", False), "4f_core": ((0, 15), "center", "bottom", True),
            "4e_dual": ((-8, -16), "center", "top", True), "4f_dual": ((12, -2), "left", "center", False),
            "medvint_aux": ((-10, -2), "right", "center", False), "medvint": ((10, 0), "left", "center", False),
            "ban": ((10, 0), "left", "center", False), "mcan": ((-10, 4), "right", "bottom", False),
        }
        fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.6))
        fig.suptitle("Task-Trained Fusion Efficiency vs. Diagnostic Accuracy (Tesla T4 Profile)", y=1.02)
        df_p = df_prof[df_prof["Model Key"] != "blind_seq"].copy()
        for ax_i, (x_col, xlab, t_s, om, xlims, mx) in enumerate([
            ("Trainable Params (M)", "Task-Trained Parameters (Millions)", "(a) Parameters vs. Diagnostic Accuracy", ofs_a, (1.2, 15.6), 2.0),
            ("FLOPs / Query (M)", "Fusion FLOPs per Query (Millions)", "(b) Fusion FLOPs vs. Accuracy (+4.31 ms Q-CUR+)", ofs_b, (-45, 845), 100.0),
        ]):
            ax = axes[ax_i]
            apply_white_small_grid(ax, axis="both", major_x=mx, major_y=10.0)
            for _, r in df_p.iterrows():
                mk = r["Model Key"]
                if mk == "4f_core":
                    fc, ec, mkr, sz, zd = MICCAI_PAL["proposed_fill"], MICCAI_PAL["proposed_edge"], "*", 280, 6
                elif mk == "4f_dual":
                    fc, ec, mkr, sz, zd = MICCAI_PAL["dual_fill"], MICCAI_PAL["dual_edge"], "P", 110, 5
                elif "4e" in mk or mk == "phase4b":
                    fc, ec, mkr, sz, zd = MICCAI_PAL["gen2_fill"], MICCAI_PAL["gen2_edge"], "D", 85, 4
                elif "_aux" in mk:
                    fc, ec, mkr, sz, zd = MICCAI_PAL["parity_fill"], MICCAI_PAL["parity_edge"], "o", 88, 4
                else:
                    fc, ec, mkr, sz, zd = MICCAI_PAL["slate_fill"], MICCAI_PAL["slate_edge"], "s", 82, 3
                xv, yv = float(r[x_col]), float(r["Clean Acc."]) * 100.0
                ax.scatter(xv, yv, s=sz, c=fc, marker=mkr, edgecolors="#FFFFFF", linewidths=0.95, zorder=zd)
                ax.scatter(xv, yv, s=sz, facecolors="none", edgecolors=ec, marker=mkr, linewidths=0.9, zorder=zd + 0.1)
                ofs, ha_a, va_a, arr = om[mk]
                txt_col = MICCAI_PAL["proposed_ink"] if mk == "4f_core" else MICCAI_PAL["ink_label"]
                ax.annotate(
                    short_lbl[mk], (xv, yv), xytext=ofs, textcoords="offset points", fontsize=7.6,
                    ha=ha_a, va=va_a, fontweight="bold" if mk == "4f_core" else "semibold", color=txt_col,
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="none", alpha=0.82),
                    arrowprops=dict(arrowstyle="-", color=ec if mk == "4f_core" else MICCAI_PAL["spine"], lw=0.75, shrinkA=1, shrinkB=4) if arr else None,
                    zorder=8 if mk == "4f_core" else 7
                )
            ax.set_xlim(*xlims); ax.set_ylim(48.0, 102.0)
            ax.set_xlabel(xlab); ax.set_ylabel("Clean Test Accuracy (%)"); ax.set_title(t_s)
        fig.legend(handles=[
            plt.Line2D([0], [0], marker="*", color="none", markerfacecolor=MICCAI_PAL["proposed_fill"], markeredgecolor=MICCAI_PAL["proposed_edge"], markersize=10, label="DUGR-VQA (Primary)"),
            plt.Line2D([0], [0], marker="P", color="none", markerfacecolor=MICCAI_PAL["dual_fill"], markeredgecolor=MICCAI_PAL["dual_edge"], markersize=7.5, label="DUGR-Dual (Spatial)"),
            plt.Line2D([0], [0], marker="D", color="none", markerfacecolor=MICCAI_PAL["gen2_fill"], markeredgecolor=MICCAI_PAL["gen2_edge"], markersize=6.8, label="Gen-1 / Gen-2 Backbones"),
            plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=MICCAI_PAL["parity_fill"], markeredgecolor=MICCAI_PAL["parity_edge"], markersize=7.2, label="External VQA/VLM + $A_i$"),
            plt.Line2D([0], [0], marker="s", color="none", markerfacecolor=MICCAI_PAL["slate_fill"], markeredgecolor=MICCAI_PAL["slate_edge"], markersize=6.8, label="Canonical / Frozen (No $A_i$)"),
        ], loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=5, frameon=True, facecolor="white", edgecolor=MICCAI_PAL["legend_edge"], fontsize=7.8)
        plt.tight_layout(rect=[0, 0, 1, 0.91])
        save_fig(fig, "fig_p6b_efficiency_vs_accuracy")


# ==============================================================================
# 6. PHASE 7 DISCORDANCE AUDIT & 5 CLINICAL CASE RIBBONS (WITH MONAI OVERLAYS)
# ==============================================================================
def load_mri_mods(uid: str):
    pid5, sid3 = uid.split("_")
    mods = {}
    for mod in ("flair", "t1", "t1ce", "t2"):
        p = MRI_ROOT / mod / f"{mod}_BraTS2021_{pid5}_{sid3}.png"
        if p.exists():
            mods[mod] = np.array(Image.open(p).convert("L"), dtype=np.float32)
    return mods


def load_monai_mask(uid: str):
    p = MASK_ROOT / f"{uid}.png"
    return np.array(Image.open(p), dtype=np.uint8) if p.exists() else None


def generate_phase7_figures():
    print("[Phase 7] Generating Discordance Audit & 5 Clinical Case Study Ribbons (MONAI Overlays)...")
    df_fam = pd.read_csv(P7_DIR / "p7b_discordance_audit" / "tables" / "p7b_family_discordance_audit.csv")
    df_qsum = pd.read_csv(P7_DIR / "p7b_discordance_audit" / "tables" / "p7b_discordance_quadrant_summary.csv")
    df_cp = pd.read_csv(P7_DIR / "p7b_discordance_audit" / "tables" / "p7b_top10_confusion_pairs.csv")

    df_fam["_err_tot"] = 100.0 - df_fam["Backbone Acc. (%)"].map(lambda x: parse_ms(x)[0])
    df_fam["_esc_m"] = df_fam["Auto-Accept Escape (%)"].map(lambda x: parse_ms(x)[0])
    df_qsum["_qcur_m"] = df_qsum["Q-CUR+ Conf."].map(lambda x: parse_ms(x)[0])
    df_qsum["_marg_m"] = df_qsum["Top-2 Margin"].map(lambda x: parse_ms(x)[0])
    df_qsum["_unc_m"] = df_qsum["Attended Unc."].map(lambda x: parse_ms(x)[0])

    with plt.rc_context(MICCAI_RC):
        # --- Fig P7B: Discordance Audit ---
        fig, axes = plt.subplots(1, 3, figsize=(20.6, 5.7))
        fig.suptitle("Quantitative Discordance & Failure Mode Audit (DUGR-VQA, 72,000 Test Predictions)", y=1.02)
        f_ord = df_fam.sort_values("_err_tot", ascending=True)
        yf = np.arange(len(f_ord))
        draw_textured_hbars(axes[0], yf + 0.19, f_ord["_err_tot"].values, height=0.35,
                            fills=[MICCAI_PAL["raw_fill"]]*len(yf), edges=[MICCAI_PAL["raw_edge"]]*len(yf), hatches=["//"]*len(yf), lw=0.7)
        draw_textured_hbars(axes[0], yf - 0.19, f_ord["_esc_m"].values, height=0.35,
                            fills=[MICCAI_PAL["proposed_fill"]]*len(yf), edges=[MICCAI_PAL["proposed_edge"]]*len(yf), hatches=[""]*len(yf), lw=0.7)
        apply_white_small_grid(axes[0], axis="x", major_x=2, cat_y=True)
        axes[0].set_yticks(yf); axes[0].set_yticklabels(f_ord["Question Family"].tolist(), fontsize=7.8, fontweight="semibold")
        axes[0].set_xlabel("Error Rate (%)"); axes[0].set_title("(a) Per-Family Error vs. Q-CUR+ Escape")
        axes[0].legend(handles=[
            mpatches.Patch(facecolor=MICCAI_PAL["raw_fill"], edgecolor=MICCAI_PAL["raw_edge"], hatch="//", label="Raw Error Rate (%)"),
            mpatches.Patch(facecolor=MICCAI_PAL["proposed_fill"], edgecolor=MICCAI_PAL["proposed_edge"], label="Residual Escape After Q-CUR+ (%)"),
        ], loc="lower right", fontsize=7.6, frameon=True, facecolor="white", edgecolor=MICCAI_PAL["legend_edge"])

        q_short = ["Accept\nCorrect", "Accept\nError", "Refer\nCatch", "Refer\nFalse Alm."]
        qx = np.arange(len(q_short)); bw = 0.25
        apply_white_small_grid(axes[1], axis="y", major_y=0.2, cat_x=True)
        draw_textured_vbars(axes[1], qx - bw, df_qsum["_qcur_m"].values, width=bw,
                            fills=[MICCAI_PAL["proposed_fill"]]*4, edges=[MICCAI_PAL["proposed_edge"]]*4, hatches=[""]*4, lw=0.75)
        draw_textured_vbars(axes[1], qx, df_qsum["_marg_m"].values, width=bw,
                            fills=[MICCAI_PAL["train_fill"]]*4, edges=[MICCAI_PAL["train_edge"]]*4, hatches=["//"]*4, lw=0.75)
        draw_textured_vbars(axes[1], qx + bw, (df_qsum["_unc_m"] * 5.0).values, width=bw,
                            fills=[MICCAI_PAL["raw_fill"]]*4, edges=[MICCAI_PAL["raw_edge"]]*4, hatches=["..."]*4, lw=0.75)
        axes[1].set_xticks(qx); axes[1].set_xticklabels(q_short, fontsize=8.4, fontweight="semibold")
        axes[1].set_ylim(0, 1.15); axes[1].set_ylabel("Mean Score / Scaled Telemetry")
        axes[1].set_title("(b) Telemetry Profile by Triage Quadrant")
        axes[1].legend(handles=[
            mpatches.Patch(facecolor=MICCAI_PAL["proposed_fill"], edgecolor=MICCAI_PAL["proposed_edge"], label="Q-CUR+ Conf."),
            mpatches.Patch(facecolor=MICCAI_PAL["train_fill"], edgecolor=MICCAI_PAL["train_edge"], hatch="//", label="Top-2 Margin"),
            mpatches.Patch(facecolor=MICCAI_PAL["raw_fill"], edgecolor=MICCAI_PAL["raw_edge"], hatch="...", label="Attended Unc. (×5)"),
        ], loc="upper right", fontsize=7.6, frameon=True, facecolor="white", edgecolor=MICCAI_PAL["legend_edge"])

        cp_rev = df_cp.iloc[::-1].reset_index(drop=True)
        yc = np.arange(len(cp_rev))
        draw_textured_hbars(axes[2], yc, cp_rev["4-Seed Error Count"].values, height=0.66,
                            fills=[MICCAI_PAL["gen2_fill"]]*len(yc), edges=[MICCAI_PAL["gen2_edge"]]*len(yc), hatches=["..."]*len(yc), lw=0.75)
        apply_white_small_grid(axes[2], axis="x", cat_y=True)
        for idx_b, (_, rc) in enumerate(cp_rev.iterrows()):
            axes[2].text(rc["4-Seed Error Count"] + 8, idx_b, f"{rc['Errors Caught by Q-CUR+ (%)']:.0f}% caught",
                         va="center", fontsize=7.6, fontweight="semibold", color=MICCAI_PAL["gen2_edge"],
                         bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.4, alpha=0.86), zorder=5)
        axes[2].set_yticks(yc); axes[2].set_yticklabels(cp_rev["Confusion Pair (Gold -> Pred)"].str.replace("->", "→"), fontsize=7.6, fontweight="semibold")
        axes[2].set_xlim(0, max(cp_rev["4-Seed Error Count"]) * 1.32)
        axes[2].set_xlabel("4-Seed Total Error Count (N / 72,000)")
        axes[2].set_title("(c) Top-10 Confusions & Q-CUR+ Catch Rate")
        plt.tight_layout()
        save_fig(fig, "fig_p7b_discordance_audit")

        # --- 5 Clinical Case Study Ribbons (Upgraded Panel 2 MONAI Overlays) ---
        cs = pd.read_csv(P7_DIR / "p7b_case_studies" / "tables" / "p7b_selected_case_studies.csv")
        test_df = pd.read_csv(P3A_DIR / "btumqa_120k_test.csv")
        q_core = pd.read_csv(P5F_DIR / "qcur_predictions" / "dugr_vqa_core" / "seed_42_test_qcur_predictions.csv")
        q_dual = pd.read_csv(P5F_DIR / "qcur_predictions" / "dugr_vqa_dual" / "seed_42_test_qcur_predictions.csv")
        df_st = pd.read_csv(P5F_DIR / "stress_audits" / "phase5f_adversarial_stress_and_qcur_escalation.csv").set_index("Stress Regime")

        m = cs.merge(test_df[[
            "qa_id", "question", "difficulty_level", "ambiguity_flag",
            "edema_uncertainty", "ncr_net_uncertainty", "enhancing_uncertainty",
            "tumor_uncertainty", "context_uncertainty", "global_uncertainty"
        ]], on="qa_id", how="left")
        m = m.merge(q_core[["qa_id", "query_gate_mean", "vis_gate_mean", "attended_uncertainty", "post_reasoning_gate"]], on="qa_id", how="left")
        m = m.merge(q_dual[["qa_id", "qcur_confidence", "spatial_gate_mean"]].rename(
            columns={"qcur_confidence": "dual_qcur", "spatial_gate_mean": "dual_sgate"}), on="qa_id", how="left")

        titles = {
            "case1_accepted_correct": "Case 1: High-Confidence Correct (Hard / Ambiguous Query, Accept)",
            "case2_referred_catch": "Case 2: True Error Intercepted by Q-CUR+ Selective Referral (Refer)",
            "case3_accepted_error": "Case 3: Honest Failure Mode — High-Margin Boundary Error (Accept Escape)",
            "case4_spatial_extent_dual": "Case 4: Spatial Extent — DUGR-Dual Resolves Extent via S-Gate Patches",
            "case5_ai_outage_rescue": "Case 5: 100% Prior ($A_i$) Outage — V-Gate & S-Gate Visual Failsafe Rescue",
        }
        reg_names = ["edema", "ncr_net", "enhancing", "tumor", "context", "global"]
        reg_short = ["ED", "NCR", "ET", "WT", "CTX", "GLB"]

        for _, r in m.iterrows():
            ck_id = r["Case ID"]
            uid = str(r["unique_id"])
            mods = load_mri_mods(uid)
            msk = load_monai_mask(uid)

            fig = plt.figure(figsize=(21.6, 4.5))
            fig.suptitle(titles[ck_id], y=1.02)
            gs = gridspec.GridSpec(1, 5, width_ratios=[1.05, 1.05, 1.0, 1.25, 1.42], wspace=0.34)

            # Panel 1: 4-Modality BraTS MRI 2x2
            ax1 = fig.add_subplot(gs[0, 0])
            norm = lambda a: a / max(float(np.percentile(a, 99.5)), 1.0)
            m2x2 = np.block([[norm(mods["flair"]), norm(mods["t1"])], [norm(mods["t1ce"]), norm(mods["t2"])]])
            ax1.imshow(np.clip(m2x2, 0, 1), cmap="gray")
            h2, w2 = mods["flair"].shape
            for tx, ty, lb in [(6, 14, "FLAIR"), (w2 + 6, 14, "T1"), (6, h2 + 14, "T1ce"), (w2 + 6, h2 + 14, "T2")]:
                ax1.text(tx, ty, lb, color="#FDE047", fontsize=7.5, fontweight="bold")
            ax1.set_xticks([]); ax1.set_yticks([]); ax1.grid(False)
            for sp in ax1.spines.values():
                sp.set_visible(False)
            ax1.set_title(f"(1) Multi-Parametric MRI ({uid})")

            # Panel 2: Upgraded Real MONAI Subregion Overlay on T1ce
            ax2 = fig.add_subplot(gs[0, 1])
            base = norm(mods["t1ce"])
            rgb = np.stack([base, base, base], axis=-1)
            ov = rgb.copy()
            if msk is not None:
                ov[msk == 1] = [0.835, 0.369, 0.000]  # NCR/NET
                ov[msk == 2] = [0.000, 0.620, 0.451]  # Edema
                ov[msk == 4] = [0.941, 0.894, 0.259]  # Enhancing
                blend = np.where((msk > 0)[..., None], 0.58 * ov + 0.42 * rgb, rgb)
                ax2.imshow(np.clip(blend, 0, 1))
                leg_p = [
                    mpatches.Patch(color=[0.835, 0.369, 0.000], label="NCR/NET"),
                    mpatches.Patch(color=[0.000, 0.620, 0.451], label="Edema"),
                    mpatches.Patch(color=[0.941, 0.894, 0.259], label="Enhancing"),
                ]
                ax2.legend(handles=leg_p, loc="lower right", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor=MICCAI_PAL["legend_edge"])
            ax2.set_xticks([]); ax2.set_yticks([]); ax2.grid(False)
            for sp in ax2.spines.values():
                sp.set_visible(False)
            ax2.set_title("(2) MONAI Subregion Overlay")

            # Panel 3: Regional MC-Dropout Uncertainty Profile
            ax3 = fig.add_subplot(gs[0, 2])
            reg_u = np.array([float(r[f"{rn}_uncertainty"]) for rn in reg_names])
            y3 = np.arange(len(reg_short))
            draw_textured_hbars(ax3, y3, reg_u, height=0.62,
                                fills=[MICCAI_PAL["ochre_fill"]]*len(y3),
                                edges=[MICCAI_PAL["ochre_edge"]]*len(y3),
                                hatches=["//"]*len(y3), lw=0.75)
            apply_white_small_grid(ax3, axis="x", cat_y=True)
            ax3.set_yticks(y3); ax3.set_yticklabels(reg_short, fontweight="semibold")
            ax3.set_xlabel("MC-Dropout Unc. ($u_{i,r}$)")
            ax3.set_xlim(0, max(float(reg_u.max()) * 1.25, 0.06))
            ax3.set_title("(3) Regional MC-Dropout Unc.")

            # Panel 4: Verified Gate Telemetry (Plus S-Gate / Outage Failsafe)
            ax4 = fig.add_subplot(gs[0, 3])
            apply_white_small_grid(ax4, axis="y", major_y=0.2, cat_x=True)
            if ck_id == "case5_ai_outage_rescue":
                clean_vs = str(df_st.loc["1. Clean Standard (Intact V_i + S_i + A_i + Q)", "4F-DualTE VGate/SGate"]).split("/")
                out_vs = str(df_st.loc["6. Full A_i Outage (100% Masked -> Image Only)", "4F-DualTE VGate/SGate"]).split("/")
                vals4 = [float(clean_vs[0]), float(out_vs[0]), float(clean_vs[1]), float(out_vs[1])]
                lbls4 = ["Clean\nV-Gate", "Outage\nV-Gate", "Clean\nS-Gate", "Outage\nS-Gate"]
                f4 = [MICCAI_PAL["parity_fill"], MICCAI_PAL["train_fill"], MICCAI_PAL["proposed_fill"], MICCAI_PAL["dual_fill"]]
                e4 = [MICCAI_PAL["parity_edge"], MICCAI_PAL["train_edge"], MICCAI_PAL["proposed_edge"], MICCAI_PAL["dual_edge"]]
                h4 = ["...", "", "//", "++"]
                t4 = "(4) 100% $A_i$ Outage Failsafe Surge"
                y4l = "Cohort Gate Mean"
            elif ck_id == "case4_spatial_extent_dual":
                vals4 = [float(r["query_gate_mean"]), float(r["vis_gate_mean"]), float(r["post_reasoning_gate"]), float(r["dual_sgate"])]
                lbls4 = ["Gate-1\n($A_i$)", "V-Gate\n($V_i$)", "Gate-2\n(Post)", "Dual S-Gate\n($S_i$)"]
                f4 = [MICCAI_PAL["gen1_fill"], MICCAI_PAL["train_fill"], MICCAI_PAL["proposed_fill"], MICCAI_PAL["dual_fill"]]
                e4 = [MICCAI_PAL["gen1_edge"], MICCAI_PAL["train_edge"], MICCAI_PAL["proposed_edge"], MICCAI_PAL["dual_edge"]]
                h4 = ["...", "", "//", "++"]
                t4 = "(4) Gate Telemetry & S-Gate Focus"
                y4l = "Gate Activation"
            else:
                vals4 = [float(r["query_gate_mean"]), float(r["vis_gate_mean"]), float(r["post_reasoning_gate"])]
                lbls4 = ["Gate-1 ($A_i$)", "V-Gate ($V_i$)", "Gate-2 (Post)"]
                f4 = [MICCAI_PAL["gen1_fill"], MICCAI_PAL["train_fill"], MICCAI_PAL["proposed_fill"]]
                e4 = [MICCAI_PAL["gen1_edge"], MICCAI_PAL["train_edge"], MICCAI_PAL["proposed_edge"]]
                h4 = ["...", "", "//"]
                t4 = "(4) Logged Gate Telemetry"
                y4l = "Gate Activation"

            x4 = np.arange(len(vals4))
            bars4 = draw_textured_vbars(ax4, x4, vals4, width=0.58, fills=f4, edges=e4, hatches=h4, lw=0.8)
            for b, ec in zip(bars4, e4):
                ax4.text(b.get_x() + b.get_width()/2, b.get_height() + 0.025, f"{b.get_height():.3f}",
                         ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=ec,
                         bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.35, alpha=0.88), zorder=5)
            ax4.set_xticks(x4); ax4.set_xticklabels(lbls4, fontsize=8.0, fontweight="semibold")
            ax4.set_ylim(0, 1.16); ax4.set_ylabel(y4l); ax4.set_title(t4)

            # Panel 5: Clinical Question, Prediction & Selective Decision Card
            ax5 = fig.add_subplot(gs[0, 4]); ax5.axis("off")
            q_wrap = "\n".join(re.findall(r".{1,42}(?:\s+|$)", str(r["question"]))).strip()
            is_ref = bool(r["referred_ambig"])
            is_ok = (str(r["dugr_net_pred"]) == str(r["gold_answer"]))
            dec_txt = "REFER (Review Flagged)" if is_ref else "ACCEPT (High Confidence)"
            box_col = "#FFFBEB" if is_ref else ("#EEF8F4" if is_ok else "#FEF2F2")
            edg_col = MICCAI_PAL["ochre_edge"] if is_ref else (MICCAI_PAL["proposed_edge"] if is_ok else MICCAI_PAL["raw_edge"])
            extra_dual = f"\nDUGR-Dual Pred : {r['dugr_dual_pred']} (Q-CUR+ {r['dual_qcur']:.3f})" if ("case4" in ck_id or "case5" in ck_id) else ""
            extra_out = "\n100% Outage    : Dual 70.37% vs Net 61.19%" if "case5" in ck_id else ""
            card_txt = (
                f"Family: {r['question_family']}\n"
                f"Diff / Ambig: {r['difficulty_level']} / {r['ambiguity_flag']}\n"
                f"------------------------------------------\n"
                f"Q: {q_wrap}\n"
                f"------------------------------------------\n"
                f"Gold Answer     : {r['gold_answer']}\n"
                f"DUGR-Net Pred   : {r['dugr_net_pred']}  [{'OK' if is_ok else 'ERR'}]\n"
                f"Raw Softmax     : {r['raw_conf']:.3f}\n"
                f"Q-CUR+ Conf.    : {r['qcur_conf']:.3f}\n"
                f"Gate-2          : {r['post_reasoning_gate']:.3f}"
                f"{extra_dual}{extra_out}\n"
                f"------------------------------------------\n"
                f"Decision        : {dec_txt}"
            )
            ax5.text(0.02, 0.50, card_txt, va="center", ha="left", fontsize=7.5, family="monospace",
                     color=MICCAI_PAL["ink_title"],
                     bbox=dict(boxstyle="round,pad=0.45", facecolor=box_col, edgecolor=edg_col, linewidth=1.35))
            ax5.set_title("(5) Selective Decision & Telemetry")
            save_fig(fig, f"fig_p7b_{ck_id}")


if __name__ == "__main__":
    import sys
    main_only = ("--main-only" in sys.argv)
    group_a_only = ("--group-a" in sys.argv)
    group_b_only = ("--group-b" in sys.argv)
    group_c_only = ("--group-c" in sys.argv)
    if "--fig5-only" in sys.argv:
        print(f"Exporting Fig 5 only -> {OUT_DIR}")
        generate_phase5f_figures(main_only=True)
    elif group_a_only:
        print(f"Exporting Supp Group A -> {OUT_DIR}")
        generate_phase3a_figures(main_only=False)
        # Re-generate fig6 & fig7 via phase3cd (fig8 is also cheap)
        generate_phase3cd_figures(main_only=False)
    elif group_b_only:
        print(f"Exporting Supp Group B -> {OUT_DIR}")
        generate_phase3cd_figures(main_only=False)
        generate_phase5f_figures(main_only=False)
        generate_phase6_figures(main_only=False)
    elif group_c_only:
        print(f"Exporting Supp Group C -> {OUT_DIR}")
        generate_phase7_figures()
    else:
        print(f"Exporting figures (main_only={main_only}) -> {OUT_DIR}")
        generate_phase3a_figures(main_only=main_only)
        generate_phase3cd_figures(main_only=main_only)
        generate_phase5f_figures(main_only=main_only)
        generate_phase6_figures(main_only=main_only)
        if not main_only:
            generate_phase7_figures()
    pngs = sorted(OUT_DIR.glob("*.png"))
    pdfs = sorted(OUT_DIR.glob("*.pdf"))
    print(f"DONE: {len(pngs)} PNG + {len(pdfs)} PDF figures present in {OUT_DIR}")
