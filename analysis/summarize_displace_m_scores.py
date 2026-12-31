"""Mean, SD and pooled DER of the modular system on DISPLACE-M, compared with the baseline clustering."""
import pandas as pd

# --------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------
OLD_CSV = "/mnt/raid0/data1/nikhil/projects/multi_kernel_learning/displace_m_pyannote_der_scores.csv"  # baseline clustering
import os
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEW_CSV = os.path.join(REPO, "data", "displace_m", "displace_m_pyannote_scpna_der_scores.csv")  # SC-pNA clustering
DROP_ID = "3836246"


def summary(d, name):
    """Print mean, SD and pooled DER."""
    d = d[d["rec_id"].astype(str) != DROP_ID]
    print(name, "n =", len(d))
    print("  DER  %.2f (%.2f)" % (d.der_percent.mean(), d.der_percent.std()))
    for c, lab in [("E_ms", "Miss"), ("E_fa", "FA"), ("E_cf", "Conf")]:
        print("  %-4s %.2f (%.2f)" % (lab, 100 * d[c].mean(), 100 * d[c].std()))
    pooled = 100 * (d.scored_time * (d.E_ms + d.E_fa + d.E_cf)).sum() / d.scored_time.sum()
    print("  pooled DER %.2f" % pooled)


old = pd.read_csv(OLD_CSV)
new = pd.read_csv(NEW_CSV)

summary(old, "baseline")
summary(new, "SC-pNA")

# Same VAD in both runs, so Miss and FA must agree recording by recording
m = old.merge(new, on="rec_id", suffixes=("_old", "_new"))
for c in ["E_ms", "E_fa"]:
    print(c, "max abs diff (old vs new):", round((m[c + "_old"] - m[c + "_new"]).abs().max(), 4))

# md-eval prints DER with two decimals, so a gap of up to 0.005 is rounding
gap = (new.der_percent - 100 * (new.E_ms + new.E_fa + new.E_cf)).abs().max()
print("DER vs sum of components, max gap (percent):", round(gap, 3))
