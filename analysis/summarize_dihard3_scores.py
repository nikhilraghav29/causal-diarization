"""Mean, SD and pooled DER of both systems on DIHARD-III.

Usage: python analysis/summarize_dihard3_scores.py [dev|eval]
"""
import os
import sys
import pandas as pd

# --------------------------------------------------------------------
# Configuration: label -> per-recording causal-matrix CSV
# --------------------------------------------------------------------
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSVS = {
    "Modular (Pyannote VAD, SC-pNA)": os.path.join(REPO, "data", "dihard3", "dihard3_pyannotevad_uemtrimmed_causal_matrix.csv"),
    "DiariZen": os.path.join(REPO, "data", "dihard3", "dihard3_diarizen_uemtrimmed_causal_matrix.csv"),
}
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "dev"
print("SPLIT =", SPLIT)
# Eval only: known corpus duplicate (of DH_DEV_0061) and two VAD failures.
EXCLUDE = ["DH_EVAL_0105", "DH_EVAL_0086", "DH_EVAL_0210"] if SPLIT == "eval" else []


def summarize(d):
    """Print mean, SD and pooled DER."""
    der = 100 * (d["E_ms_raw"] + d["E_fa_raw"] + d["E_cf_raw"])
    print("    n =", len(d))
    print("    DER  %.2f (%.2f)" % (der.mean(), der.std()))
    for c, lab in [("E_ms_raw", "Miss"), ("E_fa_raw", "FA"), ("E_cf_raw", "Conf")]:
        print("    %-4s %.2f (%.2f)" % (lab, 100 * d[c].mean(), 100 * d[c].std()))
    pooled = 100 * (d["miss_time"] + d["fa_time"] + d["error_time"]).sum() / d["scored_time"].sum()
    print("    pooled DER %.2f" % pooled)


for name, path in CSVS.items():
    df = pd.read_csv(path)
    print(name, "- splits in file:", sorted(df["split"].unique()), "- rows:", len(df))
    d_all = df[(df["split"] == SPLIT) & ~df["uri"].isin(EXCLUDE)]
    for label, d in [("all recordings", d_all),
                     ("multi-speaker only (as in the causal analysis)", d_all[d_all["A_sim"].notna()])]:
        print("  [" + label + "]")
        summarize(d)
