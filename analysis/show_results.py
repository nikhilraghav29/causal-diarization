"""Print the pooled effects of the paper from results/."""
import os

import pandas as pd

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
COLUMNS = ["estimand", "treatment", "outcome", "n", "ame", "ci_low", "ci_high", "excludes_zero"]

for system, name in (("Modular", "pyannotevad"), ("DiariZen", "diarizen")):
    print(f"\nDIHARD-III Dev, {system}")
    d = pd.read_csv(os.path.join(RESULTS, f"dihard3_{name}_dev_estimation_results.csv"))
    d = d[d.level == "pooled"]
    similarity = os.path.join(RESULTS, f"dihard3_{name}_dev_Asim_estimation_results.csv")
    if os.path.isfile(similarity):
        s = pd.read_csv(similarity)
        d = pd.concat([d, s[(s.level == "pooled") & (s.estimand == "tau5")]])
    print(d[COLUMNS].round(5).to_string(index=False))
