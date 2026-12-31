"""List every local Markov condition of the DIHARD-III graph with its p-value.

Usage: python causal/list_lmc_violations.py dev diarizen|pyannotevad
"""
import importlib
import os
import sys

SPLIT, SYSTEM = sys.argv[1], sys.argv[2]           # e.g. dev diarizen

sys.argv = ["x", SPLIT]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                      # folder that holds the script
mod = importlib.import_module(f"dihard3_{SYSTEM}_dev_causal")

# Same graph and data as in the causal script
graph = getattr(mod, f"build_graph_{SYSTEM}")()   # the 10-node DAG
df = mod.load_and_prepare_dev(mod.DATA_PATH)      # the 238 multi-speaker rows

sub = graph.subgraph([n for n in graph.nodes if n != "Y"]).copy()
df_sub = df[list(sub.nodes)].dropna()
print(f"{len(df_sub)} recordings, {sub.number_of_nodes()} nodes")

from dowhy.gcm.falsify import falsify_graph
res = falsify_graph(sub, df_sub, n_permutations=10,
                    significance_level=0.05, show_progress_bar=False)

found = {}
def walk(d):
    """Collect the p-value of every test from the DoWhy summary."""
    if isinstance(d, dict):
        for k, v in d.items():
            if isinstance(k, tuple) and len(k) == 2 and all(isinstance(s, str) for s in k):
                found[k] = v
            else:
                walk(v)
walk(res.summary)

def pval(v):                      # value may be a float or (p, flag)
    """p-value stored as a number or as (p, flag)."""
    return v[0] if isinstance(v, (tuple, list)) else v

rows = sorted(found.items(), key=lambda kv: pval(kv[1]))
print(f"\n{len(rows)} tests found\n")
print(f"{'X':6s} {'Z':6s} {'given Pa(X)':28s} {'p':>8s}  violated")
n_viol = 0
for (x, z), v in rows:
    p = pval(v)
    viol = p < 0.05
    n_viol += viol
    pa = ",".join(sorted(sub.predecessors(x))) or "-"
    print(f"{x:6s} {z:6s} {pa:28s} {p:8.4f}  {'YES' if viol else ''}")
print(f"\nViolated: {n_viol} of {len(rows)}")
print("\nRaw summary keys, in case the walk found nothing:", list(res.summary.keys()))
