"""
Regenerate Phase 3E, Phase 8A, and Phase 8B Main Paper figures into resources/new/figures/
under the unified fig0-aligned MICCAI/CVPR style (#F5F7FA cloudy canvas + white small
grid + soft-white vertical bar textures, 300 DPI PNG + vector PDF).
"""

import re
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]  # AUGR-VQA/
FIG_OUT = ROOT / "resources" / "new" / "figures"
T_NEW = ROOT / "resources" / "new" / "tables"

P8A_FIG = ROOT / "src" / "new" / "phase_8" / "p8a_external_medvqa_qcur_transfer" / "output_btumqa_p8a" / "figures"
P8B_FIG = ROOT / "src" / "new" / "phase_8" / "p8b_external_glioma_cohort_ood" / "output_btumqa_p8b" / "figures"

PAL = {
    "proposed_fill": "#25806B",
    "proposed_edge": "#1D6F5D",
    "proposed_ink":  "#0E4438",
    "dual_fill":     "#25738F",
    "dual_edge":     "#1B556B",
    "gen2_fill":     "#6776AD",
    "gen2_edge":     "#4F6399",
    "ctrl_fill":     "#D16E3C",
    "ctrl_edge":     "#8F3614",
    "ochre_fill":    "#C9873B",
    "ochre_edge":    "#8C5318",
    "raw_fill":      "#C85A4B",
    "raw_edge":      "#991B1B",
    "ax_bg":         "#F5F7FA",
    "grid_white":    "#FFFFFF",
    "ink_title":     "#1A1A1A",
    "ink_label":     "#334155",
    "ink_tick":      "#475569",
    "spine":         "#94A3B8",
    "legend_edge":   "#CBD5E1",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "Georgia", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.titlecolor": PAL["ink_title"],
    "axes.labelsize": 9.4,
    "axes.labelweight": "semibold",
    "axes.labelcolor": PAL["ink_label"],
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "xtick.color": PAL["ink_tick"],
    "ytick.color": PAL["ink_tick"],
    "legend.fontsize": 8.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.edgecolor": PAL["spine"],
    "axes.linewidth": 0.85,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "hatch.linewidth": 0.55,
})


def mean_of(val: str) -> float:
    return float(str(val).split("±")[0].strip())


def apply_white_small_grid(ax, axis="both", major_x=None, major_y=None, minor_x_div=2, minor_y_div=2, cat_x=False, cat_y=False):
    ax.set_facecolor(PAL["ax_bg"])
    ax.set_axisbelow(True)
    if major_x is not None:
        ax.xaxis.set_major_locator(ticker.MultipleLocator(major_x))
        ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(minor_x_div))
    else:
        ax.xaxis.set_minor_locator(ticker.NullLocator())
    if major_y is not None:
        ax.yaxis.set_major_locator(ticker.MultipleLocator(major_y))
        ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(minor_y_div))
    else:
        ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.grid(True, which="major", axis=axis, color=PAL["grid_white"], linestyle="-", linewidth=0.95, alpha=1.0, zorder=0)
    ax.grid(True, which="minor", axis=axis, color=PAL["grid_white"], linestyle="-", linewidth=0.48, alpha=0.95, zorder=0)
    if cat_x:
        ax.grid(True, which="major", axis="x", color=PAL["grid_white"], linestyle="-", linewidth=0.75, alpha=0.85, zorder=0)
    if cat_y:
        ax.grid(True, which="major", axis="y", color=PAL["grid_white"], linestyle="-", linewidth=0.75, alpha=0.85, zorder=0)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=3.2, width=0.8, color=PAL["spine"])


def draw_textured_vbars(ax, x_pos, heights, width, fills, edges, hatches, label=None, lw=0.72, zorder=3):
    bars = ax.bar(x_pos, heights, width=width, color=fills, edgecolor=edges, linewidth=lw, label=label, zorder=zorder)
    for xi, h, ht in zip(x_pos, heights, hatches):
        if ht:
            ax.bar([xi], [h], width=width, facecolor="none", edgecolor=(1.0, 1.0, 1.0, 0.36),
                   linewidth=0.0, hatch=ht, zorder=zorder + 0.2)
    return bars


# ==============================================================================
# 1. Regenerate fig_p8a_external_risk_coverage.{png,pdf} (Extract exact 81-pt curves)
# ==============================================================================
def extract_p8a_curves():
    raw_pdf = (P8A_FIG / "fig_p8a_external_risk_coverage.pdf").read_bytes()
    s0 = zlib.decompress(re.findall(rb"stream\r?\n(.*?)\r?\nendstream", raw_pdf, re.S)[0]).decode("latin1")
    lines = s0.splitlines()
    panels = [
        {"name": "SLAKE", "x0": 60.383807, "dx": (111.429261 - 60.383807) / 10.0,
         "y0": 46.923066, "dy": (309.634562 - 46.923066) / 16.0, "y_base": 0.0, "x_min": 50.0, "x_max": 500.0},
        {"name": "VQA-RAD", "x0": 552.083807, "dx": (603.129261 - 552.083807) / 10.0,
         "y0": 69.231315, "dy": (308.442446 - 69.231315) / 14.0, "y_base": 32.0, "x_min": 540.0, "x_max": 990.0},
    ]
    curve_styles = [
        ("0.8352941176 0.368627451 0 RG", "Raw Max-Softmax", PAL["raw_fill"], "--", 2.1),
        ("0.9019607843 0.6235294118 0 RG", "Temperature Scaling", PAL["ochre_fill"], ":", 2.1),
        ("0 0.4470588235 0.6980392157 RG", "Dirichlet (ODIR)", PAL["dual_fill"], "-.", 2.1),
        ("0.6196078431 0.4509803922 RG", "Q-CUR+", PAL["proposed_fill"], "-", 2.4),
    ]
    out = {}
    for p in panels:
        out[p["name"]] = []
        for rg_key, lbl, col, ls, lw in curve_styles:
            found = None
            for hit_idx in (i for i, l in enumerate(lines) if rg_key in l):
                pts = []
                j = hit_idx + 1
                while j < len(lines) and (lines[j].endswith(" m") or lines[j].endswith(" l") or lines[j].strip() == ""):
                    ln = lines[j].strip()
                    if ln.endswith(" m") or ln.endswith(" l"):
                        xp, yp, _ = ln.split()
                        fx, fy = float(xp), float(yp)
                        if p["x_min"] <= fx <= p["x_max"]:
                            pts.append((20.0 + (fx - p["x0"]) / p["dx"], p["y_base"] + (fy - p["y0"]) / p["dy"]))
                    j += 1
                if len(pts) >= 81 and abs(pts[0][0] - 20.0) < 0.05:
                    found = np.array(pts[:81])
                    break
            assert found is not None and abs(found[-1, 0] - 100.0) < 0.05, f"Missing 81-pt curve {p['name']} {lbl}"
            out[p["name"]].append((found[:, 0], found[:, 1], lbl, col, ls, lw))
    return out


curves_8a = extract_p8a_curves()
df8a_sl = pd.read_csv(T_NEW / "phase8a_slake_qcur_baselines.csv")
df8a_vq = pd.read_csv(T_NEW / "phase8a_vqarad_qcur_baselines.csv")


def get_p8a_aurc(df_b, method_substr):
    sub = df_b[(df_b["Backbone"] == "MedVInT-TE") & (df_b["Method"].str.contains(method_substr, regex=False))]
    return mean_of(sub.iloc[0]["AURC"])


sl_aurc = {k: get_p8a_aurc(df8a_sl, s) for k, s in [
    ("Raw Max-Softmax", "Raw Max-Softmax"),
    ("Temperature Scaling", "Temperature Scaling"),
    ("Dirichlet (ODIR)", "Dirichlet"),
    ("Q-CUR+", "Q-CUR+ (Proposed"),
]}
vq_aurc = {k: get_p8a_aurc(df8a_vq, s) for k, s in [
    ("Raw Max-Softmax", "Raw Max-Softmax"),
    ("Temperature Scaling", "Temperature Scaling"),
    ("Dirichlet (ODIR)", "Dirichlet"),
    ("Q-CUR+", "Q-CUR+ (Proposed"),
]}

fig, axes = plt.subplots(2, 1, figsize=(5.8, 4.45), sharex=True)
fig.patch.set_facecolor("#FFFFFF")
apply_white_small_grid(axes[0], axis="both", major_x=10, major_y=2)
apply_white_small_grid(axes[1], axis="both", major_x=10, major_y=2)

for ax, key, aurc_map, title in [
    (axes[0], "SLAKE", sl_aurc, "(a) SLAKE Closed-Vocab (MedVInT-TE, 4 Seeds)"),
    (axes[1], "VQA-RAD", vq_aurc, "(b) VQA-RAD Closed-Vocab (MedVInT-TE, 4 Seeds)"),
]:
    for cx, cy, lbl, col, ls, lw in curves_8a[key]:
        ax.plot(cx, cy, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} (AURC={aurc_map[lbl]:.4f})", zorder=4)
    ax.set_title(title, pad=6)
    ax.set_ylabel("Selective Risk / Error (%)", labelpad=4)
    ax.set_xlim(18.5, 101.5)
    leg = ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=PAL["legend_edge"],
                    framealpha=0.96, fontsize=7.8, borderpad=0.45)
    leg.get_frame().set_linewidth(0.8)

axes[1].set_xlabel("Auto-Accept Coverage (%)", labelpad=4)
axes[0].set_ylim(-0.3, 16.5)
axes[1].set_ylim(30.3, 46.5)
plt.tight_layout(h_pad=0.95)
fig.savefig(FIG_OUT / "fig_p8a_external_risk_coverage.png", bbox_inches="tight")
fig.savefig(FIG_OUT / "fig_p8a_external_risk_coverage.pdf", bbox_inches="tight")
plt.close(fig)
print("Regenerated fig_p8a_external_risk_coverage.{png,pdf}")


# ==============================================================================
# 2. Regenerate fig_p3e_control_and_ai_noise_stress.{png,pdf}
# ==============================================================================
df3e = pd.read_csv(T_NEW / "phase3e_control_stress_comparison.csv")
short_lbls = [
    "Clean", r"Shuf $Q$", r"Shuf $A_i$", r"50% $A_i$", r"100% $A_i$",
    "Noisy $A_i$\n" + r"$0.5\sigma$", "Noisy $A_i$\n" + r"$1.0\sigma$", "Vis Noise\n" + r"$2.0\sigma$",
]
rx = np.arange(len(df3e))
plot_specs = [
    ("DUGR-VQA Acc", "DUGR-VQA SelAcc (%)", r"DUGR-VQA (4F-Core)", PAL["proposed_fill"], PAL["proposed_edge"], ""),
    ("Prior-Only Seq Acc", "Prior-Only Seq SelAcc (%)", r"Control: Prior-Only Seq ($V_i=0$)", PAL["ctrl_fill"], PAL["ctrl_edge"], "\\\\\\"),
    ("DUGR-Dual Acc", "DUGR-Dual SelAcc (%)", r"DUGR-Dual (Spatial)", PAL["dual_fill"], PAL["dual_edge"], "///"),
    ("Additive-Seq Acc", "Additive-Seq SelAcc (%)", r"Additive-Seq (Gen-2)", PAL["gen2_fill"], PAL["gen2_edge"], "..."),
]

fig, axes = plt.subplots(2, 1, figsize=(5.9, 4.75), sharex=True)
fig.patch.set_facecolor("#FFFFFF")
wb = 0.78 / len(plot_specs)
apply_white_small_grid(axes[0], axis="both", major_y=0.2, cat_x=True)
apply_white_small_grid(axes[1], axis="both", major_y=20, cat_x=True)

for idx_m, (acc_col, sel_col, lbl, fcol, ecol, ht) in enumerate(plot_specs):
    off = (idx_m - (len(plot_specs) - 1) / 2.0) * wb
    accs = [mean_of(v) for v in df3e[acc_col]]
    sels = [mean_of(v) for v in df3e[sel_col]]
    draw_textured_vbars(axes[0], rx + off, accs, wb, [fcol]*len(rx), [ecol]*len(rx), [ht]*len(rx), label=lbl, lw=0.68)
    draw_textured_vbars(axes[1], rx + off, sels, wb, [fcol]*len(rx), [ecol]*len(rx), [ht]*len(rx), label=lbl, lw=0.68)

axes[1].set_xticks(rx)
axes[1].set_xticklabels(short_lbls, rotation=18, ha="right")

axes[0].set_ylim(0, 1.07)
axes[0].set_ylabel("Diagnostic Accuracy", labelpad=4)
axes[0].set_title(r"(a) Accuracy Under Prior Outage & Corrupted $A_i$", pad=6)
axes[1].set_ylim(0, 107.0)
axes[1].set_ylabel("Auto-Accept SelAcc (%)", labelpad=4)
axes[1].set_title(r"(b) Q-CUR+ Selective Safety Under Stress", pad=6)

hl, ll = axes[0].get_legend_handles_labels()
leg = fig.legend(hl, ll, loc="upper center", bbox_to_anchor=(0.53, 1.005), ncol=2, frameon=True,
                 facecolor="#FFFFFF", edgecolor=PAL["legend_edge"], framealpha=0.97, fontsize=7.9, borderpad=0.45)
leg.get_frame().set_linewidth(0.8)
plt.tight_layout(rect=[0, 0, 1, 0.885], h_pad=0.95)
fig.savefig(FIG_OUT / "fig_p3e_control_and_ai_noise_stress.png", bbox_inches="tight")
fig.savefig(FIG_OUT / "fig_p3e_control_and_ai_noise_stress.pdf", bbox_inches="tight")
plt.close(fig)
print("Regenerated fig_p3e_control_and_ai_noise_stress.{png,pdf}")


# ==============================================================================
# 3. Regenerate fig_p8b_ood_shift_and_escalation.{png,pdf}
# ==============================================================================
raw_pdf = (P8B_FIG / "fig_p8b_ood_shift_and_escalation.pdf").read_bytes()
s0 = zlib.decompress(re.findall(rb"stream\r?\n(.*?)\r?\nendstream", raw_pdf, re.S)[0]).decode("latin1")
lines = s0.splitlines()

x0, dx = 60.243011, (110.936477 - 60.243011) / 10.0
y0, dy = 58.720725, (308.062772 - 58.720725) / 20.0

curve_defs = [
    ("0.6196078431 0.4509803922 RG", "DUGR-Net (4F-Core) Q-CUR+", PAL["proposed_fill"], "-", 2.35, 0.1884),
    ("0.8352941176 0.368627451 0 RG", "DUGR-Net (4F-Core) Raw Softmax", PAL["raw_fill"], "--", 2.05, 0.2933),
    ("0.4470588235 0.6980392157 RG", "DUGR-Dual (4F-DualTE) Q-CUR+", PAL["dual_fill"], "-", 2.35, 0.1777),
    ("0.9019607843 0.6235294118 0 RG", "DUGR-Dual (4F-DualTE) Raw Softmax", PAL["ochre_fill"], "--", 2.05, 0.2846),
]

extracted_curves = []
for rg_key, lbl, col, ls, lw, aurc_val in curve_defs:
    found = None
    for hit_idx in (i for i, l in enumerate(lines) if rg_key in l):
        pts = []
        j = hit_idx + 1
        while j < len(lines) and (lines[j].endswith(" m") or lines[j].endswith(" l") or lines[j].strip() == ""):
            ln = lines[j].strip()
            if ln.endswith(" m") or ln.endswith(" l"):
                xp, yp, _ = ln.split()
                pts.append((20.0 + (float(xp) - x0) / dx, 15.0 + (float(yp) - y0) / dy))
            j += 1
        if len(pts) >= 81 and abs(pts[0][0] - 20.0) < 0.05:
            found = np.array(pts[:81])
            break
    assert found is not None and abs(found[-1, 0] - 100.0) < 0.05, f"Could not extract 81-pt curve for {lbl}"
    extracted_curves.append((found[:, 0], found[:, 1], lbl, col, ls, lw, aurc_val))

df8b_tri = pd.read_csv(T_NEW / "phase8b_ood_triage_utility.csv")
dugr_int = df8b_tri[(df8b_tri["Model"].str.contains("DUGR-Net")) & (df8b_tri["Regime"].str.contains("Intact"))].iloc[0]
dugr_out = df8b_tri[(df8b_tri["Model"].str.contains("DUGR-Net")) & (df8b_tri["Regime"].str.contains("Outage"))].iloc[0]

fig, axes = plt.subplots(2, 1, figsize=(5.8, 4.75), gridspec_kw={"height_ratios": [1.0, 1.04]})
fig.patch.set_facecolor("#FFFFFF")
apply_white_small_grid(axes[0], axis="both", major_x=10, major_y=5)

for cx, cy, lbl, col, ls, lw, aurc_val in extracted_curves:
    axes[0].plot(cx, cy, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} (AURC={aurc_val:.4f})", zorder=4)

axes[0].set_title(r"(a) UCSF-PDGM Zero-Shot OOD Risk-Coverage ($N=12{,}000$)", pad=6)
axes[0].set_xlabel("Auto-Accept Coverage (%)", labelpad=4)
axes[0].set_ylabel("Selective Risk / Error (%)", labelpad=4)
axes[0].set_xlim(18.5, 101.5)
axes[0].set_ylim(13.5, 46.5)
leg0 = axes[0].legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=PAL["legend_edge"],
                      framealpha=0.96, fontsize=7.5, borderpad=0.40)
leg0.get_frame().set_linewidth(0.8)

apply_white_small_grid(axes[1], axis="both", major_y=20, cat_x=True)
cats = ["In-Domain\nBTUMQA-120K", "UCSF-PDGM\nOOD Intact", "UCSF-PDGM\n" + r"100% $A_i$ Outage"]
flags = [mean_of(df3e.iloc[0]["DUGR-VQA Flag (%)"]), mean_of(dugr_int["Table IV Flag (%)"]), mean_of(dugr_out["Table IV Flag (%)"])]
sels = [mean_of(df3e.iloc[0]["DUGR-VQA SelAcc (%)"]), mean_of(dugr_int["Table IV SelAcc (%)"]), mean_of(dugr_out["Table IV SelAcc (%)"])]

x = np.arange(len(cats))
bw = 0.34
b1 = draw_textured_vbars(axes[1], x - bw / 2, flags, bw, [PAL["ochre_fill"]]*3, [PAL["ochre_edge"]]*3, ["///"]*3,
                         label="Autonomous Referral Flag Rate (%)", lw=0.75)
b2 = draw_textured_vbars(axes[1], x + bw / 2, sels, bw, [PAL["proposed_fill"]]*3, [PAL["proposed_edge"]]*3, [""]*3,
                         label="Accepted Prediction SelAcc (%)", lw=0.75)
for bars, col in [(b1, PAL["ochre_edge"]), (b2, PAL["proposed_ink"])]:
    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.6, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=col, zorder=4)

axes[1].set_xticks(x)
axes[1].set_xticklabels(cats)
axes[1].set_ylim(0, 122.0)
axes[1].set_yticks([0, 20, 40, 60, 80, 100])
axes[1].set_title("(b) Zero-Shot Q-CUR+ Triage Escalation Under Domain Shift", pad=6)
axes[1].set_ylabel("Percentage (%)", labelpad=4)
leg1 = axes[1].legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=PAL["legend_edge"],
                      framealpha=0.96, fontsize=7.6, borderpad=0.40)
leg1.get_frame().set_linewidth(0.8)

plt.tight_layout(h_pad=1.05)
fig.savefig(FIG_OUT / "fig_p8b_ood_shift_and_escalation.png", bbox_inches="tight")
fig.savefig(FIG_OUT / "fig_p8b_ood_shift_and_escalation.pdf", bbox_inches="tight")
plt.close(fig)
print("Regenerated fig_p8b_ood_shift_and_escalation.{png,pdf}")
