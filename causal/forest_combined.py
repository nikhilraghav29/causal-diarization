"""Forest figure with all five estimands, DIHARD-III, both systems.

Usage: python causal/forest_combined.py [dev|eval]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "dev"
if SPLIT not in ("dev", "eval"):
    raise ValueError(f"SPLIT must be 'dev' or 'eval', got {SPLIT!r}")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
SEP = os.environ.get("SEP_FACTOR", "A_sep")
TAG = "" if SEP == "A_sep" else "_Asim"
SYSTEMS = [
    ("Modular",
     os.path.join(RESULTS_DIR, f"dihard3_pyannotevad_{SPLIT}{TAG}_estimation_results.csv"),
     "#2a78d6", "o"),
    ("DiariZen",
     os.path.join(RESULTS_DIR, f"dihard3_diarizen_{SPLIT}{TAG}_estimation_results.csv"),
     "#eb6834", "D"),
]
OUT_DIR = os.path.join(RESULTS_DIR, "forest_plots")
SUFFIX = ("" if SPLIT == "dev" else "_eval") + TAG

PANELS = [
    ("tau1", r"$\tau_1$: $A_{\mathrm{ovl}} \rightarrow E_{\mathrm{ms}}$", ""),
    ("tau2", r"$\tau_2$: $A_{\mathrm{snr}} \rightarrow E_{\mathrm{cf}}$", "per dB"),
    ("tau3", r"$\tau_3$: $A_{\mathrm{snr}} \rightarrow E_{\mathrm{fa}}$", "per dB"),
    ("tau4", r"$\tau_4$: $A_{\mathrm{rev}} \rightarrow E_{\mathrm{cf}}$", "per dB"),
    ("tau5", r"$\tau_5$: $A_{\mathrm{%s}} \rightarrow E_{\mathrm{cf}}$" % SEP[2:], ""),
]
DOMAINS = ["audiobooks", "broadcast_interview", "clinical", "court", "cts",
           "maptask", "meeting", "restaurant", "socio_field", "socio_lab",
           "webvideo"]
ROWS = [""] + DOMAINS
OFFSET = 0.18

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix",
                     "font.size": 7, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def load(path):
    """Read the results of one system."""
    df = pd.read_csv(path)
    df["domain"] = df["domain"].fillna("")
    if "converged" not in df.columns:
        df["converged"] = True
    return df


def main():
    frames = [load(p) for _, p, _, _ in SYSTEMS]
    # Keep only domains with at least one estimate in either system
    doms = [d for d in DOMAINS if any((f["domain"] == d).any() for f in frames)]
    rows = [""] + doms
    fig, axes = plt.subplots(1, len(PANELS), figsize=(7.0, 2.7), sharey=True)
    for ax, (est, title, unit) in zip(axes, PANELS):
        for k, ((_, _, colour, marker), df) in enumerate(zip(SYSTEMS, frames)):
            dy = -OFFSET / 2 if k == 0 else OFFSET / 2
            for y, dom in enumerate(rows):
                level = "pooled" if dom == "" else "domain"
                r = df[(df.estimand == est) & (df.level == level) & (df.domain == dom)]
                if r.empty:
                    continue
                r = r.iloc[0]
                lo, hi = r["ci_low"], r["ci_high"]
                has_ci = pd.notna(lo) and pd.notna(hi)
                sig = has_ci and (lo > 0 or hi < 0)
                if has_ci:
                    ax.plot([lo, hi], [y + dy] * 2, color=colour, lw=0.9,
                            solid_capstyle="round", zorder=1)
                ax.scatter([r["ame"]], [y + dy], marker=marker,
                           s=18 if dom == "" else 11,
                           facecolor=colour if sig else "white",
                           edgecolor=colour, lw=0.8, zorder=2)
                if str(r["converged"]) == "False":
                    ax.annotate("†", (1.0, y), xycoords=("axes fraction", "data"),
                                ha="right", va="center", fontsize=7)
        ax.axvline(0, color="#8a8a85", ls="--", lw=0.5, zorder=0)
        ax.axhline(0.5, color="#d6d5d0", lw=0.5, zorder=0)
        ax.set_title(title, fontsize=7.5)
        ax.tick_params(axis="y", length=0)
        ax.locator_params(axis="x", nbins=3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels(["Pooled"] + [d.replace("_", " ") for d in doms])
    axes[0].get_yticklabels()[0].set_fontweight("bold")
    axes[0].set_ylim(len(rows) - 0.5, -0.6)
    handles = [Line2D([], [], marker=m, color=c, ls="", markersize=4, label=lab)
               for lab, _, c, m in SYSTEMS]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=0.6)
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        out = os.path.join(OUT_DIR, f"forest_all{SUFFIX}.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
