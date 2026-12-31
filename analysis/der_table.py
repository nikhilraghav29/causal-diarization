"""DIHARD-III Dev rows of the DER table, for the recordings that have a balanced F-ratio."""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "dihard3")
f = pd.read_csv(os.path.join(DATA, "dihard3_F_bal.csv"))[["uri", "F_bal"]]
for system, name in (("Modular", "pyannotevad"), ("DiariZen", "diarizen")):
    d = pd.read_csv(os.path.join(DATA, f"dihard3_{name}_uemtrimmed_causal_matrix.csv"))
    d = d[(d.split == "dev") & (d.A_spk >= 2)].merge(f, on="uri", how="left")
    for label, s in (("all recordings", d), ("with F_bal", d.dropna(subset=["F_bal"]))):
        parts = {"DER": s.E_ms_raw + s.E_fa_raw + s.E_cf_raw, "Miss": s.E_ms_raw,
                 "FA": s.E_fa_raw, "Conf.": s.E_cf_raw}
        row = "  ".join(f"{k} {100*v.mean():.2f} +- {100*v.std():.2f}" for k, v in parts.items())
        print(f"{system:9s} {label:15s} n={len(s)}  {row}  "
              f"Pooled {100*(s.miss_time+s.fa_time+s.error_time).sum()/s.scored_time.sum():.2f}")
