"""DISPLACE-M causal analysis, modular system.

Usage: python causal/displace_m_pyannote_causal.py
"""
import os
import warnings
import numpy as np
import pandas as pd
import networkx as nx

warnings.filterwarnings("ignore")

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACOUSTIC_FACTORS_PATH = os.path.join(REPO, "data", "displace_m", "displace_m_factors.csv")
PYANNOTE_SCORES_PATH = os.path.join(REPO, "data", "displace_m", "displace_m_pyannote_scpna_der_scores.csv")

SEP_COLUMN = os.environ.get("SEP_COLUMN", "F_bal")
EPS = 1e-4
N_BOOTSTRAP = 200
CI_LEVEL = 0.95

KEEP_SNR_EDGES = False


# --------------------------------------------------------------------
# 0. Load and merge
# --------------------------------------------------------------------
def load_and_prepare(acoustic_path, scores_path):
    """Load the data and clip the errors into (0, 1)."""
    acoustic = pd.read_csv(acoustic_path)
    scores = pd.read_csv(scores_path)

    acoustic = acoustic.rename(columns={
        "file_id":                 "file_id",
        "overlap_percent":         "A_ovl",
        "snr_db":                  "A_snr",
        "abs_diff_pitch":          "A_pit",
        "abs_diff_F3":             "A_f3",
        SEP_COLUMN:                "A_sep",
        "speaker_turn_per_minute": "A_trn",
    })
    acoustic_cols = ["file_id", "A_ovl", "A_snr", "A_pit", "A_f3", "A_sep", "A_trn"]
    acoustic = acoustic[acoustic_cols]

    # Clip the error fractions into (0, 1)
    scores = scores.rename(columns={"rec_id": "file_id"})
    for col in ["E_ms", "E_fa", "E_cf"]:
        scores[col] = scores[col].clip(EPS, 1 - EPS)

    df = pd.merge(acoustic, scores[["file_id", "E_ms", "E_fa", "E_cf", "der_percent"]],
                  on="file_id", how="inner")

    n_acoustic, n_scores, n_merged = len(acoustic), len(scores), len(df)
    print(f"Acoustic factors: {n_acoustic} recordings")
    print(f"Pyannote-VAD scores: {n_scores} recordings")
    print(f"Merged (inner join): {n_merged} recordings")
    if n_merged < min(n_acoustic, n_scores):
        dropped_acoustic = set(acoustic["file_id"]) - set(scores["file_id"])
        dropped_scores = set(scores["file_id"]) - set(acoustic["file_id"])
        if dropped_acoustic:
            print(f"  WARNING: {len(dropped_acoustic)} file_ids in acoustic factors "
                  f"had no matching score: {sorted(dropped_acoustic)[:10]}"
                  f"{' ...' if len(dropped_acoustic) > 10 else ''}")
        if dropped_scores:
            print(f"  WARNING: {len(dropped_scores)} file_ids in scores "
                  f"had no matching acoustic factors: {sorted(dropped_scores)[:10]}"
                  f"{' ...' if len(dropped_scores) > 10 else ''}")

    df["Y"] = (df["E_ms"] + df["E_fa"] + df["E_cf"]).clip(EPS, 1 - EPS)
    max_drift = (df["Y"] * 100 - df["der_percent"]).abs().max()
    print(f"Sanity check: max |E_ms+E_fa+E_cf - der_percent/100| * 100 = {max_drift:.4f} "
          f"(should be ~0; large drift indicates a parsing or clipping issue)")

    df = df.drop(columns=["der_percent"])
    return df


# --------------------------------------------------------------------
# 1. Causal graphs, full and pruned
# --------------------------------------------------------------------
def build_full_graph():
    """Initial graph, with the voice-quality edges."""
    return nx.DiGraph([
        ("A_ovl", "E_ms"), ("A_snr", "E_cf"), ("A_snr", "E_fa"),
        ("A_trn", "E_fa"), ("A_sep", "E_cf"), ("A_pit", "E_cf"),
        ("A_f3",  "E_cf"), ("E_ms", "Y"), ("E_fa", "Y"), ("E_cf", "Y"),
    ])


def build_trimmed_graph(keep_snr_edges=True):
    """Pruned graph, used for estimation."""
    edges = [
        ("A_ovl", "E_ms"),   # tau1
        ("A_trn", "E_fa"),   # tau4
        ("A_sep", "E_cf"),   # tau5
        ("E_ms", "Y"), ("E_fa", "Y"), ("E_cf", "Y"),
    ]
    if keep_snr_edges:
        edges += [("A_snr", "E_cf"), ("A_snr", "E_fa")]   # tau2, tau3
    return nx.DiGraph(edges)


def active_estimands(keep_snr_edges=True):
    """Estimands that belong to the pruned graph."""
    est = [
        ("tau1", "A_ovl", "E_ms"),
        ("tau4", "A_trn", "E_fa"),
        ("tau5", "A_sep", "E_cf"),
    ]
    if keep_snr_edges:
        est += [("tau2", "A_snr", "E_cf"), ("tau3", "A_snr", "E_fa")]
    order = {"tau1": 1, "tau2": 2, "tau3": 3, "tau4": 4, "tau5": 5}
    return sorted(est, key=lambda e: order[e[0]])


# --------------------------------------------------------------------
# 2. Mechanism adequacy
# --------------------------------------------------------------------
def fit_and_evaluate_gcm(graph, df):
    """Fit the causal mechanisms and evaluate them."""
    from dowhy import gcm

    print("\n" + "=" * 78)
    print("MECHANISM ADEQUACY — GCM fit + evaluation (trimmed graph)")
    print("=" * 78)

    scm = gcm.StructuralCausalModel(graph)
    summary = gcm.auto.assign_causal_mechanisms(scm, df)
    print(summary)

    gcm.fit(scm, df)

    print("\n" + "-" * 78)
    print("Model evaluation (CRPS per node, ANM assumption, KL, falsification)")
    print("-" * 78)
    evaluation = gcm.evaluate_causal_model(
        scm, df,
        compare_mechanism_baselines=True,
        evaluate_invertibility_assumptions=True,
    )
    print(evaluation)
    return scm


# --------------------------------------------------------------------
# 3. Falsification
# --------------------------------------------------------------------
def falsify(graph, df, label):
    """Graph falsification test with permuted graphs."""
    from dowhy.gcm.falsify import falsify_graph
    print("\n" + "=" * 78)
    print(f"FALSIFICATION — {label}")
    print("=" * 78)
    sub_nodes = [n for n in graph.nodes if n != "Y"]
    subgraph = graph.subgraph(sub_nodes).copy()
    result = falsify_graph(subgraph, df[sub_nodes],
                           n_permutations=100,
                           show_progress_bar=False,
                           suggestions=False)
    print(result)
    return result


# --------------------------------------------------------------------
# 4. Estimates with confidence intervals
# --------------------------------------------------------------------
def estimate_and_refute(graph, df, estimands):
    """Estimate each effect with an interval and run the refutation tests."""
    from dowhy import CausalModel

    print("\n" + "=" * 78)
    print("ESTIMATION — ATE with 95% bootstrap CI, then refutation")
    print("=" * 78)

    clean_graph = nx.DiGraph(graph.edges())
    gml = "\n".join(nx.generate_gml(clean_graph))
    results = []

    for name, treatment, outcome in estimands:
        print("\n" + "-" * 78)
        print(f"{name}:  {treatment} -> {outcome}")
        print("-" * 78)

        model = CausalModel(data=df, treatment=treatment, outcome=outcome, graph=gml)
        estimand = model.identify_effect(proceed_when_unidentifiable=True)
        backdoor = estimand.get_backdoor_variables()
        print(f"  Adjustment set: {backdoor if backdoor else 'empty (unconfounded)'}")

        estimate = model.estimate_effect(
            estimand,
            method_name="backdoor.linear_regression",
            confidence_intervals=True,
            test_significance=True,
        )
        ate = estimate.value
        try:
            ci = estimate.get_confidence_intervals(
                confidence_level=CI_LEVEL,
                method="bootstrap",
                num_simulations=N_BOOTSTRAP,
            )
            lo, hi = float(np.ravel(ci)[0]), float(np.ravel(ci)[-1])
            excludes_zero = (lo > 0) or (hi < 0)
            ci_str = f"[{lo:+.5f}, {hi:+.5f}]" + ("  *excludes 0*" if excludes_zero else "")
        except Exception as e:
            lo = hi = None
            ci_str = f"(CI unavailable: {type(e).__name__})"

        print(f"  ATE: {ate:+.5f}   95% CI: {ci_str}")

        r = model.refute_estimate(
            estimand, estimate,
            method_name="placebo_treatment_refuter",
            placebo_type="permute", random_seed=RANDOM_SEED,
        )
        print(f"  placebo new={r.new_effect:+.5f}  (should be ~0)")

        results.append({
            "estimand": name, "treatment": treatment, "outcome": outcome,
            "ate": ate, "ci_low": lo, "ci_high": hi,
        })

    return results


# --------------------------------------------------------------------
# 5. Sensitivity to unobserved confounding
# --------------------------------------------------------------------
def sensitivity(gml, df, estimand_spec):
    """Range of an estimate under a simulated hidden confounder."""
    from dowhy import CausalModel

    name, treatment, outcome = estimand_spec
    print("\n" + "=" * 78)
    print(f"SENSITIVITY — {name} ({treatment} -> {outcome}) to hidden confounding")
    print("=" * 78)

    model = CausalModel(data=df, treatment=treatment, outcome=outcome, graph=gml)
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    estimate = model.estimate_effect(estimand, method_name="backdoor.linear_regression")

    res = model.refute_estimate(
        estimand, estimate,
        method_name="add_unobserved_common_cause",
        confounders_effect_on_treatment="linear",
        confounders_effect_on_outcome="linear",
        effect_strength_on_treatment=np.array([0.001, 0.005, 0.01, 0.02]),
        effect_strength_on_outcome=np.array([0.001, 0.005, 0.01, 0.02]),
    )
    print(res)
    print("\n  Read as: the original estimate is the top-left (weakest confounding)")
    print("  corner; the estimate degrades as hypothesised confounding strengthens.")
    return res


# --------------------------------------------------------------------
# Main
# --------------------------------------------------------------------
def main():
    df = load_and_prepare(ACOUSTIC_FACTORS_PATH, PYANNOTE_SCORES_PATH)
    print(f"\nFinal merged dataset: {df.shape[0]} files.")
    print(f"KEEP_SNR_EDGES = {KEEP_SNR_EDGES}\n")

    full = build_full_graph()
    trimmed = build_trimmed_graph(KEEP_SNR_EDGES)
    estimands = active_estimands(KEEP_SNR_EDGES)

    print("Trimmed graph edges:")
    for u, v in trimmed.edges:
        print(f"    {u} -> {v}")

    falsify(full, df, "FULL graph (7-edge, for comparison)")
    falsify(trimmed, df, "TRIMMED graph (3-edge, oracle-VAD-accepted structure)")

    # Mechanism adequacy (GCM fit + evaluation) on the trimmed graph.
    fit_and_evaluate_gcm(trimmed, df)

    results = estimate_and_refute(trimmed, df, estimands)

    # Sensitivity to unobserved confounding, for every retained estimand.
    clean_graph = nx.DiGraph(trimmed.edges())
    gml = "\n".join(nx.generate_gml(clean_graph))
    for name, treatment, outcome in estimands:
        sensitivity(gml, df, (name, treatment, outcome))

    print("\n" + "=" * 78)
    print("SUMMARY — trimmed graph, Pyannote VAD")
    print("=" * 78)
    print(f"{'estimand':9s} {'treatment':9s} {'outcome':8s} {'ATE':>10s}  {'95% CI':>26s}")
    for r in results:
        if r["ci_low"] is not None:
            ci = f"[{r['ci_low']:+.5f}, {r['ci_high']:+.5f}]"
            flag = "  *" if (r["ci_low"] > 0 or r["ci_high"] < 0) else ""
        else:
            ci, flag = "n/a", ""
        print(f"{r['estimand']:9s} {r['treatment']:9s} {r['outcome']:8s} "
              f"{r['ate']:>+10.5f}  {ci:>26s}{flag}")
    print("\n  * = 95% CI excludes zero (the effect is distinguishable from null).")
    print("  Compare against oracle-VAD: tau1=+0.0015 [+0.00003,+0.0037], "
          "tau5=-0.101 [-0.142,-0.049], tau4 n.s.")


if __name__ == "__main__":
    main()
