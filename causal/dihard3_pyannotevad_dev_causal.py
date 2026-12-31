"""DIHARD-III causal analysis, modular system.

Usage: python causal/dihard3_pyannotevad_dev_causal.py [dev|eval]
"""
import os
import sys
import warnings
import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import dirichlet as scipy_dirichlet
from scipy.optimize import minimize
warnings.filterwarnings("ignore")

RANDOM_SEED = 42

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "dev"
if SPLIT not in ("dev", "eval"):
    raise ValueError(f"SPLIT must be 'dev' or 'eval', got {SPLIT!r}")
np.random.seed(RANDOM_SEED)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(REPO, "data", "dihard3", "dihard3_pyannotevad_uemtrimmed_causal_matrix.csv")
RESULTS_DIR = os.path.join(REPO, "results")

# Speaker factor for tau5: A_sep (balanced F-ratio, default) or A_sim (cosine similarity).
SEP = os.environ.get("SEP_FACTOR", "A_sep")
if SEP not in ("A_sim", "A_sep"):
    raise ValueError(f"SEP_FACTOR must be A_sim or A_sep, got {SEP!r}")
SEP_SUFFIX = "" if SEP == "A_sep" else "_Asim"
FR_PATH = os.path.join(REPO, "data", "dihard3", "dihard3_F_bal.csv")

EPS = 1e-6
N_BOOTSTRAP = 200
CI_LEVEL = 0.95
REFERENCE_DOMAIN = "cts"
MIN_VARIANCE_TOL = 1e-8

# Eval recordings that are left out: one duplicate, two VAD failures.
KNOWN_EVAL_ONLY_DUPLICATE = "DH_EVAL_0105"      # duplicate of DH_DEV_0061
KNOWN_EVAL_ONLY_VAD_FAILURES = ["DH_EVAL_0086", "DH_EVAL_0210"]


# --------------------------------------------------------------------
# 1. Load and prepare
# --------------------------------------------------------------------
def load_and_prepare_dev(path):
    """Load one split, keep recordings with a balanced F-ratio, clip the errors into (0, 1)."""
    df_full = pd.read_csv(path)
    if "A_sep" not in df_full.columns:
        fr = pd.read_csv(FR_PATH)[["uri", "F_bal"]].rename(columns={"F_bal": "A_sep"})
        df_full = df_full.merge(fr, on="uri", how="left")
        print(f"Merged A_sep (balanced F-ratio) from {os.path.basename(FR_PATH)}.")
    print(f"Full matrix loaded: {len(df_full)} recordings "
          f"(both splits, pre-filtering).")

    required = ["uri", "split", "D", "A_ovl", "A_snr", "A_rev", "A_spk",
                SEP, "E_ms", "E_fa", "E_cf"]
    missing = [c for c in required if c not in df_full.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Keep one split
    df = df_full[df_full["split"] == SPLIT].copy().reset_index(drop=True)
    print(f"Restricted to {SPLIT} split: {len(df)} recordings.")

    if SPLIT == "eval":
        drop = [KNOWN_EVAL_ONLY_DUPLICATE] + KNOWN_EVAL_ONLY_VAD_FAILURES
        present = [u for u in drop if u in df["uri"].values]
        df = df[~df["uri"].isin(drop)].reset_index(drop=True)
        print(f"  Excluded {len(present)} known eval issues: {present}. "
              f"{len(df)} recordings remain.")

    n_before = len(df)
    df = df.dropna(subset=["A_sep", "A_sim"]).reset_index(drop=True)
    print(f"  Kept {len(df)} recordings with a balanced F-ratio "
          f"(dropped {n_before - len(df)} without one).")

    # Check that the known problem recordings are not present
    if KNOWN_EVAL_ONLY_DUPLICATE in df["uri"].values:
        print(f"  [WARN] Known duplicate {KNOWN_EVAL_ONLY_DUPLICATE} found "
              f"in {SPLIT} split — this was expected to be eval-only. Re-check "
              f"before proceeding.")
    else:
        print(f"  Confirmed: known corpus duplicate "
              f"({KNOWN_EVAL_ONLY_DUPLICATE}) not present in {SPLIT} split, as expected.")

    found_vad_failures = [u for u in KNOWN_EVAL_ONLY_VAD_FAILURES if u in df["uri"].values]
    if found_vad_failures:
        print(f"  [WARN] Known VAD-failure recording(s) found in {SPLIT} split: "
              f"{found_vad_failures} — expected these to be eval-only. Re-check.")
    else:
        print(f"  Confirmed: known VAD-failure outliers "
              f"({KNOWN_EVAL_ONLY_VAD_FAILURES}) not present in {SPLIT} split, as expected.")

    # Beta regression needs values strictly inside (0, 1).
    for col in ["E_ms", "E_cf"]:
        n_at_boundary = ((df[col] < EPS) | (df[col] > 1 - EPS)).sum()
        df[col] = df[col].clip(EPS, 1 - EPS)
        if n_at_boundary:
            print(f"  [{col}] {n_at_boundary} recordings clipped at boundary.")

    n_at_boundary_fa = ((df["E_fa"] < EPS) | (df["E_fa"] > 1 - EPS)).sum()
    df["E_fa"] = df["E_fa"].clip(EPS, 1 - EPS)
    efa_var = df["E_fa"].var()
    print(f"  E_fa: variance = {efa_var:.6f}, "
          f"{n_at_boundary_fa} recordings clipped at boundary.")
    if efa_var < MIN_VARIANCE_TOL:
        print(f"  [WARN] E_fa variance is near-zero even under estimated "
              f"VAD — tau3 may not be reliably estimable on this subset. "
              f"This would be unexpected for a Pyannote-VAD run; investigate "
              f"before proceeding.")
    else:
        print(f"  E_fa has genuine variance, as expected for an estimated-"
              f"VAD system. tau3 is live for this analysis.")

    for col, raw_col in [("E_ms", "E_ms_raw"), ("E_fa", "E_fa_raw"), ("E_cf", "E_cf_raw")]:
        if raw_col in df_full.columns:
            raw_vals = df_full[df_full["uri"].isin(df["uri"])][raw_col]
            n_out_of_range = ((raw_vals < 0) | (raw_vals > 1)).sum()
            if n_out_of_range:
                print(f"  [WARN] {n_out_of_range} dev recordings have raw "
                      f"{raw_col} outside [0,1] — inspect before trusting "
                      f"the clipped {col} values for these rows.")

    df["Y"] = df["E_ms"] + df["E_fa"] + df["E_cf"]

    df["D"] = df["D"].astype(str)
    if REFERENCE_DOMAIN not in df["D"].unique():
        raise ValueError(
            f"Reference domain '{REFERENCE_DOMAIN}' not found in D column "
            f"of the dev subset. Available: {sorted(df['D'].unique())}"
        )

    print(f"\nDomains present in {SPLIT} split: {sorted(df['D'].unique())}")
    print(f"Per-domain counts:")
    print(df["D"].value_counts().sort_index())

    return df


# --------------------------------------------------------------------
# 2. Causal graph
# --------------------------------------------------------------------
def build_graph_pyannotevad():
    """Causal graph (Fig. 2 of the paper)."""
    edges = [
        ("D", "A_ovl"), ("D", "A_snr"), ("D", "A_rev"),
        ("D", "A_spk"), ("D", SEP),
        ("A_ovl", "E_ms"),           # tau1
        ("A_snr", "E_cf"),           # tau2
        ("A_snr", "E_fa"),           # tau3
        ("A_rev", "E_cf"),           # tau4
        (SEP, "E_cf"),           # tau5
        ("A_snr", "E_ms"),
        ("A_spk", "E_cf"),
        ("E_ms", "Y"), ("E_fa", "Y"), ("E_cf", "Y"),   # deterministic sum
    ]
    g = nx.DiGraph(edges)
    return g


ESTIMANDS_PYANNOTE = [
    {"name": "tau1", "treatment": "A_ovl", "outcome": "E_ms", "adjustment_extra": []},
    {"name": "tau2", "treatment": "A_snr", "outcome": "E_cf", "adjustment_extra": []},
    {"name": "tau3", "treatment": "A_snr", "outcome": "E_fa", "adjustment_extra": []},
    {"name": "tau4", "treatment": "A_rev", "outcome": "E_cf", "adjustment_extra": []},
    {"name": "tau5", "treatment": SEP, "outcome": "E_cf", "adjustment_extra": []},
]


# --------------------------------------------------------------------
# 3. Identification
# --------------------------------------------------------------------
def is_valid_backdoor_set(graph, treatment, outcome, Z):
    """Check the backdoor criterion with d-separation."""
    Z = set(Z)
    if treatment in Z or outcome in Z:
        return False
    descendants = nx.descendants(graph, treatment)
    if Z & descendants:
        return False

    backdoor_graph = graph.copy()
    backdoor_graph.remove_edges_from(list(graph.out_edges(treatment)))

    try:
        return nx.is_d_separator(backdoor_graph, {treatment}, {outcome}, Z)
    except AttributeError:
        return nx.d_separated(backdoor_graph, {treatment}, {outcome}, Z)


def get_backdoor_set_dowhy(graph, treatment, outcome):
    """Adjustment set found by DoWhy, for information only."""
    from dowhy import CausalModel

    clean_graph = nx.DiGraph(graph.edges())
    gml = "\n".join(nx.generate_gml(clean_graph))
    model = CausalModel(
        data=pd.DataFrame(columns=list(graph.nodes)),
        treatment=treatment, outcome=outcome, graph=gml,
    )
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    return estimand.get_backdoor_variables()


def confirm_adjustment_sets_pyannotevad(graph):
    """Check the adjustment set of each estimand."""
    for est in ESTIMANDS_PYANNOTE:
        expected = sorted(set(["D"] + est["adjustment_extra"]))
        valid = is_valid_backdoor_set(graph, est["treatment"], est["outcome"], expected)

        dowhy_choice = get_backdoor_set_dowhy(graph, est["treatment"], est["outcome"])
        agrees = sorted(dowhy_choice) == expected

        flag = "OK" if valid else "INVALID — not a backdoor set for this graph"
        note = "" if agrees else f"  (DoWhy independently found {sorted(dowhy_choice)} — also valid, informational only)"
        print(f"  {est['name']:5s} {est['treatment']:6s} -> {est['outcome']:5s} "
              f"adjustment={expected}  [{flag}]{note}")

        if not valid:
            raise RuntimeError(
                f"{est['name']}: adjustment set {expected} does NOT satisfy "
                f"the backdoor criterion on the Pyannote-VAD graph. Resolve "
                f"before proceeding."
            )

# --------------------------------------------------------------------
# 4. Estimation: Beta regression, AME and bootstrap
# --------------------------------------------------------------------
import statsmodels.api as sm
from statsmodels.othermod.betareg import BetaModel


def has_variance(series, tol=MIN_VARIANCE_TOL):
    """True if the column varies enough to be used in a regression."""
    return series.var(skipna=True) > tol


def _build_design_matrix(df, treatment, extra_adjusters, use_domain_dummies):
    """Design matrix: constant, treatment, extra adjusters, domain dummies."""
    X = pd.DataFrame({"const": 1.0, treatment: df[treatment].values}, index=df.index)

    for col in extra_adjusters:
        X[col] = df[col].values

    if use_domain_dummies:
        dummies = pd.get_dummies(df["D"], prefix="D", drop_first=False)
        ref_col = f"D_{REFERENCE_DOMAIN}"
        if ref_col in dummies.columns:
            dummies = dummies.drop(columns=[ref_col])
        X = pd.concat([X, dummies.astype(float)], axis=1)

    return X


def fit_beta_ame(df, treatment, outcome, extra_adjusters, use_domain_dummies=True):
    """Beta regression and average marginal effect (AME) of the treatment."""
    X = _build_design_matrix(df, treatment, extra_adjusters, use_domain_dummies)
    y = df[outcome].values

    try:
        model = BetaModel(endog=y, exog=X.values)
        result = model.fit(disp=False)
    except Exception as e:
        print(f"    [ERROR] Beta regression failed to fit for "
              f"{treatment} -> {outcome}: {e}")
        return None, np.nan, False, X.columns.tolist()

    converged = None
    if hasattr(result, "mle_retvals") and result.mle_retvals is not None:
        converged = bool(result.mle_retvals.get("converged", False))

    treatment_idx = X.columns.get_loc(treatment)
    beta_treatment = result.params[treatment_idx]

    linear_pred = X.values @ result.params[:X.shape[1]]
    mu = 1.0 / (1.0 + np.exp(-linear_pred))

    ame = np.mean(mu * (1 - mu) * beta_treatment)

    return result, ame, converged, X.columns.tolist()


def bootstrap_ame(df, treatment, outcome, extra_adjusters,
                   use_domain_dummies=True, n_boot=N_BOOTSTRAP,
                   ci_level=CI_LEVEL, seed=RANDOM_SEED):
    """Percentile bootstrap interval of the AME."""
    rng = np.random.RandomState(seed)
    n = len(df)
    ames = []
    n_converged = 0

    for b in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        boot_df = df.iloc[idx].reset_index(drop=True)

        if not has_variance(boot_df[treatment]):
            continue

        _, ame, converged, _ = fit_beta_ame(
            boot_df, treatment, outcome, extra_adjusters, use_domain_dummies)

        if np.isnan(ame):
            continue

        ames.append(ame)
        if converged:
            n_converged += 1

    if len(ames) < n_boot * 0.5:
        print(f"    [WARN] Only {len(ames)}/{n_boot} bootstrap fits "
              f"succeeded for {treatment} -> {outcome} — CI unreliable.")
        return None, None, False, n_converged

    alpha = 1 - ci_level
    lo = np.percentile(ames, 100 * alpha / 2)
    hi = np.percentile(ames, 100 * (1 - alpha / 2))
    excludes_zero = (lo > 0) or (hi < 0)

    return lo, hi, excludes_zero, n_converged

# --------------------------------------------------------------------
# 5. Per-domain estimation
# --------------------------------------------------------------------
def per_domain_estimation(df, estimands):
    """AME of each estimand within each domain."""
    domains = sorted(df["D"].unique())
    results = []

    for est in estimands:
        name = est["name"]
        treatment = est["treatment"]
        outcome = est["outcome"]
        extra = est["adjustment_extra"]

        print(f"\n  {name}: {treatment} -> {outcome}")

        for domain in domains:
            sub = df[df["D"] == domain].dropna(
                subset=[treatment, outcome] + extra).copy()
            n = len(sub)

            if n < 5:
                print(f"    {domain:25s} n={n:3d}  SKIPPED (n < 5)")
                continue

            if not has_variance(sub[treatment]):
                print(f"    {domain:25s} n={n:3d}  SKIPPED (no treatment variance)")
                continue

            _, ame, converged, _ = fit_beta_ame(
                sub, treatment, outcome, extra,
                use_domain_dummies=False)

            lo, hi, excl_zero, n_conv = bootstrap_ame(
                sub, treatment, outcome, extra,
                use_domain_dummies=False)

            ci_str = f"[{lo:+.5f}, {hi:+.5f}]" if lo is not None else "n/a"
            sig = "  *" if excl_zero else ""
            conv_str = "" if converged else "  [NOT CONVERGED]"

            print(f"    {domain:25s} n={n:3d}  AME={ame:+.5f}  "
                  f"95% CI={ci_str}{sig}{conv_str}")

            results.append({
                "estimand": name, "treatment": treatment,
                "outcome": outcome, "domain": domain,
                "n": n, "ame": ame, "ci_low": lo, "ci_high": hi,
                "excludes_zero": excl_zero, "converged": converged,
            })

    return results

# --------------------------------------------------------------------
# 6. E-value sensitivity analysis
# --------------------------------------------------------------------
def compute_evalue(rr):
    """E-value of a risk ratio (RR >= 1)."""
    if rr < 1.0:
        return None
    return rr + np.sqrt(rr * (rr - 1.0))


def ame_to_rr(ame, mean_outcome):
    """Approximate risk ratio from an AME."""
    if mean_outcome <= 0:
        return None
    rr = (mean_outcome + abs(ame)) / mean_outcome
    return max(rr, 1.0)  # numerical guard


def evalue_analysis(df, estimands, pooled_results):
    """E-values of all significant pooled estimands."""
    print("\n" + "=" * 78)
    print("BLOCK 6 — E-value sensitivity analysis (Sec. VI.E)")
    print("=" * 78)
    print(f"  {'estimand':7s} {'treatment':9s} {'outcome':8s} "
          f"{'mu_bar':>8s} {'RR':>7s} {'E(point)':>9s} {'E(CI)':>9s}")

    pooled_by_name = {r["estimand"]: r for r in pooled_results}
    rows = []

    for est in estimands:
        name = est["name"]
        treatment = est["treatment"]
        outcome = est["outcome"]
        extra = est["adjustment_extra"]

        r = pooled_by_name.get(name)
        if r is None:
            continue

        # Skip non-significant estimands
        if not r.get("excludes_zero", False):
            print(f"  {name:7s} {treatment:9s} {outcome:8s}  "
                  f"[null — no E-value computed]")
            continue

        sub = df.dropna(subset=[treatment, outcome] + extra).copy()
        mu_bar = sub[outcome].mean()

        ame = r["ame"]
        ci_low = r["ci_low"]
        ci_high = r["ci_high"]

        # CI boundary closer to null
        if ame > 0:
            ci_boundary = ci_low   # positive effect: lower bound closer to 0
        else:
            ci_boundary = ci_high  # negative effect: upper bound closer to 0

        rr_point = ame_to_rr(ame, mu_bar)
        rr_ci = ame_to_rr(ci_boundary, mu_bar)

        ev_point = compute_evalue(rr_point) if rr_point else None
        ev_ci = compute_evalue(rr_ci) if rr_ci else None

        ev_point_str = f"{ev_point:.3f}" if ev_point else "n/a"
        ev_ci_str = f"{ev_ci:.3f}" if ev_ci else "n/a"
        rr_str = f"{rr_point:.3f}" if rr_point else "n/a"

        print(f"  {name:7s} {treatment:9s} {outcome:8s} "
              f"{mu_bar:>8.4f} {rr_str:>7s} {ev_point_str:>9s} {ev_ci_str:>9s}")

        rows.append({
            "estimand": name, "treatment": treatment, "outcome": outcome,
            "mu_bar": mu_bar, "ame": ame,
            "rr_point": rr_point, "rr_ci": rr_ci,
            "evalue_point": ev_point, "evalue_ci": ev_ci,
        })

    return rows

# --------------------------------------------------------------------
# 7. Graph falsification
# --------------------------------------------------------------------
def falsify(graph, df):
    """Graph falsification test with permuted graphs."""
    from dowhy.gcm.falsify import falsify_graph

    print("\n" + "=" * 78)
    print("BLOCK 7 — Graph falsification (local Markov condition tests)")
    print("=" * 78)

    # Build falsification subgraph: exclude Y (deterministic sum node).
    nodes_to_exclude = {"Y"}
    sub_nodes = [n for n in graph.nodes if n not in nodes_to_exclude]
    sub_graph = graph.subgraph(sub_nodes).copy()

    print(f"  Falsification subgraph: {sub_graph.number_of_nodes()} nodes, "
          f"{sub_graph.number_of_edges()} edges.")
    print(f"  Excluded from falsification: {nodes_to_exclude} "
          f"(deterministic sum node — faithfulness would be violated).")
    print(f"  E_fa included: variance = {df['E_fa'].var():.6f} "
          f"(non-degenerate under Pyannote-VAD estimated VAD).")

    # Prepare data: only columns present in the subgraph
    cols_needed = [n for n in sub_nodes if n in df.columns]
    df_sub = df[cols_needed].dropna().copy()
    print(f"  Recordings used for falsification: {len(df_sub)} "
          f"(after dropping NaN rows, mainly A_sim missing for "
          f"single-speaker recordings).")

    print("\n  Running falsify_graph() — this may take a moment...")
    try:
        result = falsify_graph(
            sub_graph,
            df_sub,
            n_permutations=1000,
            significance_level=0.05,
            show_progress_bar=False,
        )
        print(result)
    except Exception as e:
        print(f"  [ERROR] falsify_graph() failed: {e}")
        return None

    return result

# --------------------------------------------------------------------
# 8. Compositional analysis
# --------------------------------------------------------------------
def fit_dirichlet_ame(df, treatment, extra_adjusters, use_domain_dummies=True):
    """Dirichlet regression of the three error shares, with AMEs."""
    X = _build_design_matrix(df, treatment, extra_adjusters, use_domain_dummies)
    X_arr = X.values.astype(float)
    n, p = X_arr.shape

    # Composition outcome: (pi_ms, pi_fa, pi_cf), clipped for numerical stability
    Y = np.column_stack([
        df["E_ms"].values / df["Y"].values,
        df["E_fa"].values / df["Y"].values,
        df["E_cf"].values / df["Y"].values,
    ]).clip(EPS, 1 - EPS)
    # Re-normalize rows to sum exactly to 1 after clipping
    Y = Y / Y.sum(axis=1, keepdims=True)

    n_params = 2 * p + 1

    def neg_loglik(params):
        """Negative log-likelihood."""
        beta_ms = params[:p]
        beta_fa = params[p:2*p]
        log_phi = params[2*p]
        phi = np.exp(log_phi)

        eta_ms = X_arr @ beta_ms
        eta_fa = X_arr @ beta_fa
        eta_cf = np.zeros(n)

        # Softmax across three categories
        eta = np.column_stack([eta_ms, eta_fa, eta_cf])
        eta_max = eta.max(axis=1, keepdims=True)
        exp_eta = np.exp(eta - eta_max)
        mu = exp_eta / exp_eta.sum(axis=1, keepdims=True)  # (n, 3)

        alpha = phi * mu  # (n, 3)
        alpha = np.clip(alpha, 1e-8, None)

        try:
            ll = np.sum([
                scipy_dirichlet.logpdf(Y[i], alpha[i])
                for i in range(n)
            ])
        except Exception:
            return 1e10

        return -ll

    # Initialize at zero (intercept-only, uniform composition)
    x0 = np.zeros(n_params)
    x0[2*p] = np.log(10.0)

    try:
        res = minimize(neg_loglik, x0, method="L-BFGS-B",
                       options={"maxiter": 500, "ftol": 1e-9})
        converged = res.success
    except Exception as e:
        return np.nan, np.nan, np.nan, False

    params = res.x
    beta_ms = params[:p]
    beta_fa = params[p:2*p]
    log_phi = params[2*p]
    phi = np.exp(log_phi)

    # Fitted mu for each recording
    eta_ms = X_arr @ beta_ms
    eta_fa = X_arr @ beta_fa
    eta_cf = np.zeros(n)
    eta = np.column_stack([eta_ms, eta_fa, eta_cf])
    eta_max = eta.max(axis=1, keepdims=True)
    exp_eta = np.exp(eta - eta_max)
    mu = exp_eta / exp_eta.sum(axis=1, keepdims=True)  # (n, 3)

    treat_idx = X.columns.get_loc(treatment)
    b_ms_t = beta_ms[treat_idx]
    b_fa_t = beta_fa[treat_idx]
    b_cf_t = 0.0  # reference

    beta_t = np.array([b_ms_t, b_fa_t, b_cf_t])  # (3,)

    # weighted sum: sum_j mu_j * beta_j_T  for each recording
    weighted = (mu * beta_t[np.newaxis, :]).sum(axis=1)  # (n,)

    ame_ms = np.mean(mu[:, 0] * (b_ms_t - weighted))
    ame_fa = np.mean(mu[:, 1] * (b_fa_t - weighted))
    ame_cf = np.mean(mu[:, 2] * (b_cf_t - weighted))

    return ame_ms, ame_fa, ame_cf, converged

def fit_dirichlet_ame(df, treatment, extra_adjusters, use_domain_dummies=True):
    """Dirichlet regression of the three error shares, with AMEs."""
    X = _build_design_matrix(df, treatment, extra_adjusters, use_domain_dummies)
    X_arr = X.values.astype(float)
    n, p = X_arr.shape

    # Composition outcome: (pi_ms, pi_fa, pi_cf), clipped for numerical stability
    Y = np.column_stack([
        df["E_ms"].values / df["Y"].values,
        df["E_fa"].values / df["Y"].values,
        df["E_cf"].values / df["Y"].values,
    ]).clip(EPS, 1 - EPS)
    # Re-normalize rows to sum exactly to 1 after clipping
    Y = Y / Y.sum(axis=1, keepdims=True)

    # Parameter vector: [beta_ms (p,), beta_fa (p,), log_phi (1,)]
    n_params = 2 * p + 1

    def neg_loglik(params):
        """Negative log-likelihood."""
        beta_ms = params[:p]
        beta_fa = params[p:2*p]
        log_phi = params[2*p]
        phi = np.exp(log_phi)

        eta_ms = X_arr @ beta_ms
        eta_fa = X_arr @ beta_fa
        eta_cf = np.zeros(n)

        # Softmax across three categories
        eta = np.column_stack([eta_ms, eta_fa, eta_cf])
        eta_max = eta.max(axis=1, keepdims=True)
        exp_eta = np.exp(eta - eta_max)
        mu = exp_eta / exp_eta.sum(axis=1, keepdims=True)  # (n, 3)

        alpha = phi * mu
        alpha = np.clip(alpha, 1e-8, None)

        try:
            ll = np.sum([scipy_dirichlet.logpdf(Y[i], alpha[i]) for i in range(n)])
        except Exception:
            return 1e10
        return -ll

    x0 = np.zeros(n_params)
    x0[2*p] = np.log(10.0)

    try:
        res = minimize(neg_loglik, x0, method="L-BFGS-B",
                       options={"maxiter": 500, "ftol": 1e-9})
        converged = res.success
    except Exception:
        return np.nan, np.nan, np.nan, False

    params = res.x
    beta_ms = params[:p]
    beta_fa = params[p:2*p]
    log_phi = params[2*p]
    phi = np.exp(log_phi)

    # Fitted mu
    eta_ms = X_arr @ beta_ms
    eta_fa = X_arr @ beta_fa
    eta_cf = np.zeros(n)
    eta = np.column_stack([eta_ms, eta_fa, eta_cf])
    eta_max = eta.max(axis=1, keepdims=True)
    exp_eta = np.exp(eta - eta_max)
    mu = exp_eta / exp_eta.sum(axis=1, keepdims=True)

    # AME computation
    treat_idx = X.columns.get_loc(treatment)
    b_ms_t = beta_ms[treat_idx]
    b_fa_t = beta_fa[treat_idx]
    b_cf_t = 0.0

    beta_t = np.array([b_ms_t, b_fa_t, b_cf_t])
    weighted = (mu * beta_t[np.newaxis, :]).sum(axis=1)

    ame_ms = np.mean(mu[:, 0] * (b_ms_t - weighted))
    ame_fa = np.mean(mu[:, 1] * (b_fa_t - weighted))
    ame_cf = np.mean(mu[:, 2] * (b_cf_t - weighted))

    return ame_ms, ame_fa, ame_cf, converged

def compositional_analysis(df, estimands, pooled_results):
    """Effect on the total error and on the shares of miss, false alarm and confusion."""
    print("\n" + "=" * 78)
    print("BLOCK 8 — Compositional analysis (Sec. VI.D)")
    print("=" * 78)
    print("  Full 3-component Dirichlet on 2-simplex "
          "(E_fa non-zero under Pyannote-VAD).")
    print("  NOTE: Point estimates only (bootstrap CIs omitted for speed).")

    pooled_by_name = {r["estimand"]: r for r in pooled_results}
    rows = []

    for est in estimands:
        name = est["name"]
        treatment = est["treatment"]
        outcome = est["outcome"]
        extra = est["adjustment_extra"]

        r = pooled_by_name.get(name)
        if r is None or not r.get("excludes_zero", False):
            print(f"\n  {name} ({treatment}): null estimand — skipped.")
            continue

        cols_needed = [treatment, "E_ms", "E_fa", "E_cf", "Y", "D"] + extra
        sub = df.dropna(subset=cols_needed).copy()

        if not has_variance(sub[treatment]):
            continue

        sub["Y_clipped"] = sub["Y"].clip(EPS, 1 - EPS)

        print(f"\n  {name}: {treatment}")

        # (a) Beta regression on Y (total DER)
        _, ame_y, conv_y, _ = fit_beta_ame(
            sub, treatment, "Y_clipped", extra, use_domain_dummies=True)
        lo_y, hi_y, excl_y, _ = bootstrap_ame(
            sub, treatment, "Y_clipped", extra, use_domain_dummies=True)
        ci_y = f"[{lo_y:+.5f}, {hi_y:+.5f}]" if lo_y is not None else "n/a"
        print(f"    (a) Y (total DER):      AME={ame_y:+.5f}  "
              f"95% CI={ci_y}{'  *' if excl_y else ''}")

        # (b) Dirichlet regression on (pi_ms, pi_fa, pi_cf) — point estimate only
        ame_ms, ame_fa, ame_cf, conv_dir = fit_dirichlet_ame(
            sub, treatment, extra, use_domain_dummies=True)

        print(f"    (b) pi_ms (miss share) : AME={ame_ms:+.5f}")
        print(f"    (b) pi_fa (FA share)   : AME={ame_fa:+.5f}")
        print(f"    (b) pi_cf (conf share) : AME={ame_cf:+.5f}")

        # Interpretation
        excl_y_val = excl_y
        any_comp_sig = any(abs(v) > 0.01 for v in [ame_ms, ame_fa, ame_cf])
        direction = "increases" if ame_y > 0 else "decreases"
        if excl_y_val and any_comp_sig:
            interp = f"{direction} total error AND shifts composition"
        elif excl_y_val and not any_comp_sig:
            interp = f"{direction} total error, composition ~unchanged"
        elif not excl_y_val and any_comp_sig:
            interp = "redistributes error, total ~unchanged"
        else:
            interp = "no detectable effect on total or composition"
        print(f"    Interpretation: {interp}")

        rows.append({
            "estimand": name, "treatment": treatment,
            "ame_Y": ame_y, "excl_zero_Y": excl_y,
            "ame_pi_ms": ame_ms,
            "ame_pi_fa": ame_fa,
            "ame_pi_cf": ame_cf,
            "converged_dirichlet": conv_dir,
            "interpretation": interp,
        })

    return rows

# --------------------------------------------------------------------
# 9. Mechanism adequacy
# --------------------------------------------------------------------
def evaluate_mechanism_adequacy(df, graph):
    """R^2 and additive-noise test of each mechanism."""
    from dowhy import gcm

    print("\n" + "=" * 78)
    print(f"BLOCK 9 — GCM: mechanism adequacy (R^2 / ANM), Pyannote-VAD {SPLIT} split")
    print("=" * 78)

    cols_needed = [n for n in graph.nodes if n in df.columns]
    df_sub = df[cols_needed].dropna().copy()
    print(f"  Complete-case subset for GCM fit: n={len(df_sub)} "
          f"(dropped for missing A_sim).")

    causal_model = gcm.StructuralCausalModel(graph)
    gcm.auto.assign_causal_mechanisms(causal_model, df_sub)
    gcm.fit(causal_model, df_sub)

    print("\n  Evaluating fitted mechanisms (this may take a moment)...")
    result = gcm.evaluate_causal_model(
        causal_model, df_sub,
        evaluate_causal_structure=False,
        compare_mechanism_baselines=True,
    )
    print(result)

    return result

# --------------------------------------------------------------------
# 10. E-values, 10th-to-90th percentile contrast
# --------------------------------------------------------------------
def evalue_sensitivity_pyannotevad(df, estimands, pooled_results):
    """E-values of the significant estimands (10th-to-90th percentile contrast)."""
    import numpy as np

    print("\n" + "=" * 78)
    print("BLOCK 10 — E-value sensitivity (Sec. VI.F)")
    print("=" * 78)
    print("  10th-90th percentile risk-ratio contrast; U_ann framing per Sec. IV.G.")
    print("  Reported only for estimands whose 95% CI excludes zero.")

    pooled_by_name = {r["estimand"]: r for r in pooled_results}
    rows = []

    for est in estimands:
        name = est["name"]
        treatment = est["treatment"]
        outcome = est["outcome"]
        extra = est["adjustment_extra"]

        r = pooled_by_name.get(name)
        if r is None or not r.get("excludes_zero", False):
            print(f"  {name}: skipped (CI includes zero; E-value not "
                  f"informative for a null effect).")
            continue

        cols_needed = [treatment, outcome, "D"] + extra
        sub = df.dropna(subset=cols_needed).copy()

        p10 = sub[treatment].quantile(0.10)
        p90 = sub[treatment].quantile(0.90)
        mean_t = sub[treatment].mean()
        sd_t = sub[treatment].std()

        # Refit at p10 and p90 with domain held at sample composition
        _, ame_p10, _, _ = fit_beta_ame(
            sub.assign(**{treatment: p10}), treatment, outcome, extra,
            use_domain_dummies=True)
        mu_p10, mu_p90 = None, None  # placeholder — use predicted means directly

        # Predict mu at p10 and p90 using the fitted model's design matrix
        X = _build_design_matrix(sub, treatment, extra, use_domain_dummies=True)
        import statsmodels.api as sm
        X_arr = X.values.astype(float)
        y = sub[outcome].clip(EPS, 1 - EPS).values
        model = sm.GLM(y, sm.add_constant(X_arr), family=sm.families.Binomial())
        fit_result = model.fit()

        X_p10 = X_arr.mean(axis=0, keepdims=True)
        X_p90 = X_arr.mean(axis=0, keepdims=True)
        treat_idx = list(X.columns).index(treatment)
        X_p10[0, treat_idx] = p10
        X_p90[0, treat_idx] = p90

        mu_p10 = fit_result.predict(sm.add_constant(X_p10, has_constant='add'))[0]
        mu_p90 = fit_result.predict(sm.add_constant(X_p90, has_constant='add'))[0]

        rr = mu_p90 / mu_p10 if mu_p10 > 0 else np.nan
        evalue_point = rr + np.sqrt(rr * (rr - 1)) if rr >= 1 else \
                       (1/rr) + np.sqrt((1/rr) * ((1/rr) - 1))

        ci_lo, ci_hi = r["ci_low"], r["ci_high"]
        ame_near_null = ci_lo if abs(ci_lo) < abs(ci_hi) else ci_hi
        # Approximate: scale RR by ratio of near-null AME to point AME
        rr_ci = 1 + (rr - 1) * (ame_near_null / r["ame"]) if r["ame"] != 0 else rr
        evalue_ci = rr_ci + np.sqrt(rr_ci * (rr_ci - 1)) if rr_ci >= 1 else \
                    (1/rr_ci) + np.sqrt((1/rr_ci) * ((1/rr_ci) - 1))

        print(f"  {name}: {treatment} -> {outcome}")
        print(f"    p10={p10:.3f} p90={p90:.3f}; mu(p10)={mu_p10:.5f} mu(p90)={mu_p90:.5f}")
        print(f"    RR (p10->p90 contrast) = {rr:.4f}")
        print(f"    E-value (point estimate) = {evalue_point:.3f}")
        print(f"    E-value (CI limit nearest null) = {evalue_ci:.3f}")

        rows.append({"estimand": name, "treatment": treatment, "rr": rr,
                     "evalue_point": evalue_point, "evalue_ci": evalue_ci})

    return rows

if __name__ == "__main__":
    print("=" * 78)
    print(f"BLOCK 1: Load and prepare ({SPLIT} split)")
    print("=" * 78)
    df = load_and_prepare_dev(DATA_PATH)
    print(f"\nBlock 1 complete. {len(df)} recordings ready for graph "
          f"construction (Block 2).")

    print("\n" + "=" * 78)
    print("BLOCK 2: Causal graph (Pyannote-VAD variant)")
    print("=" * 78)
    graph = build_graph_pyannotevad()
    print(f"Graph has {graph.number_of_nodes()} nodes, "
          f"{graph.number_of_edges()} edges.")
    print("\nEdges:")
    for u, v in graph.edges:
        label = ""
        for est in ESTIMANDS_PYANNOTE:
            if est["treatment"] == u and est["outcome"] == v:
                label = f"  <- {est['name']} (confirmatory)"
        print(f"    {u} -> {v}{label}")

    efa_in_degree = graph.in_degree("E_fa")
    print(f"\nE_fa in-degree: {efa_in_degree} "
          f"(was 0 in the oracle-VAD graph; expected 1 here)")
    if efa_in_degree != 1:
        print("  [WARN] Unexpected in-degree for E_fa — check edge list above.")
    else:
        print("  Confirmed: A_snr -> E_fa is the only parent of E_fa, as intended.")
    print(f"\nBlock 2 complete. {len(ESTIMANDS_PYANNOTE)} confirmatory "
          f"estimands defined (tau1, tau2, tau3, tau4, tau5).")

    print("\n" + "=" * 78)
    print("BLOCK 3: Identification (backdoor criterion check)")
    print("=" * 78)
    confirm_adjustment_sets_pyannotevad(graph)
    print(f"\nBlock 3 complete. All estimands\' adjustment sets verified.")

    print("\n" + "=" * 78)
    print("BLOCK 4: Estimation (Beta regression AME + bootstrap CI)")
    print("=" * 78)
    pooled_results = []
    for est in ESTIMANDS_PYANNOTE:
        name = est["name"]
        treatment = est["treatment"]
        outcome = est["outcome"]
        extra = est["adjustment_extra"]

        sub = df.dropna(subset=[treatment, outcome] + extra).copy()

        if not has_variance(sub[treatment]):
            print(f"  {name}: {treatment} has no variance — skipped.")
            continue

        _, ame, converged, _ = fit_beta_ame(sub, treatment, outcome, extra)
        lo, hi, excl_zero, n_conv = bootstrap_ame(sub, treatment, outcome, extra)

        ci_str = f"[{lo:+.5f}, {hi:+.5f}]" if lo is not None else "n/a"
        sig = "  *" if excl_zero else ""
        conv_str = "" if converged else "  [NOT CONVERGED]"
        print(f"  {name:5s} {treatment:6s} -> {outcome:5s}  "
              f"n={len(sub):3d}  AME={ame:+.5f}  95% CI={ci_str}{sig}{conv_str}")

        pooled_results.append({
            "estimand": name, "treatment": treatment, "outcome": outcome,
            "n": len(sub), "ame": ame, "ci_low": lo, "ci_high": hi,
            "excludes_zero": excl_zero, "converged": converged,
        })

    print(f"\nBlock 4 complete. {len(pooled_results)} estimands computed.")

    print("\n" + "=" * 78)
    print("BLOCK 5: Per-domain estimation")
    print("=" * 78)
    domain_results = per_domain_estimation(df, ESTIMANDS_PYANNOTE)
    print(f"\nBlock 5 complete. {len(domain_results)} (estimand, domain) "
          f"pairs computed.")

    print("\n" + "=" * 78)
    print("BLOCK 6: E-value, one-unit approximation (diagnostic only; not saved)")
    print("=" * 78)
    evalue_results = evalue_analysis(df, ESTIMANDS_PYANNOTE, pooled_results)
    print(f"\nBlock 6 complete. {len(evalue_results)} E-values computed.")

    print("\n" + "=" * 78)
    print("BLOCK 7: Graph falsification")
    print("=" * 78)
    falsify(graph, df)
    print("\nBlock 7 complete.")

    print("\n" + "=" * 78)
    print("BLOCK 9: Mechanism adequacy (R^2 / ANM)")
    print("=" * 78)
    mechanism_result = evaluate_mechanism_adequacy(df, graph)
    print("\nBlock 9 complete.")

    print("\n" + "=" * 78)
    print("BLOCK 10: E-value sensitivity (Sec. VI.F)")
    print("=" * 78)
    print("  10th-90th percentile risk-ratio contrast; U_ann framing per Sec. IV.G.")
    print("  Reported only for estimands whose 95% CI excludes zero.")
    from dihard3_causal import evalue_analysis
    evalue_results_pyannotevad = evalue_analysis(df, ESTIMANDS_PYANNOTE, pooled_results)
    print("\nBlock 10 complete.")

    print("\n" + "=" * 78)
    print("BLOCK 8: Compositional analysis")
    print("=" * 78)
    comp_results = compositional_analysis(df, ESTIMANDS_PYANNOTE, pooled_results)
    print(f"\nBlock 8 complete. {len(comp_results)} estimands analysed.")

    # Write the results
    print("\n" + "=" * 78)
    print("FINAL SUMMARY")
    print("=" * 78)

    # Add 'level' column to distinguish pooled vs. domain results
    for r in pooled_results:
        r["level"] = "pooled"
    for r in domain_results:
        r["level"] = "domain"

    # Combine all results for CSV output
    all_results = pd.DataFrame(pooled_results + domain_results)
    out_path = os.path.join(
        RESULTS_DIR,
        f"dihard3_pyannotevad_{SPLIT}{SEP_SUFFIX}_estimation_results.csv"
    )
    all_results.to_csv(out_path, index=False)
    print(f"\nFull pooled + per-domain results written to:")
    print(f"  {out_path}")

    if evalue_results_pyannotevad:
        ev_path = os.path.join(
            RESULTS_DIR,
            f"dihard3_pyannotevad_{SPLIT}{SEP_SUFFIX}_evalues.csv"
        )
        pd.DataFrame(evalue_results_pyannotevad).to_csv(ev_path, index=False)
        print(f"\nE-value results written to:")
        print(f"  {ev_path}")

    if comp_results:
        comp_path = os.path.join(
            RESULTS_DIR,
            f"dihard3_pyannotevad_{SPLIT}{SEP_SUFFIX}_compositional.csv"
        )
        pd.DataFrame(comp_results).to_csv(comp_path, index=False)
        print(f"\nCompositional results written to:")
        print(f"  {comp_path}")

    print("\n" + "=" * 78)
    print("CONVERGENCE SUMMARY")
    print("=" * 78)
    n_total = len(all_results)
    n_converged = int((all_results["converged"] == True).sum())
    n_not_converged = int((all_results["converged"] == False).sum())
    n_unknown = n_total - n_converged - n_not_converged
    print(f"  {n_converged}/{n_total} point-estimate fits converged.")
    if n_not_converged:
        print(f"  [WARN] {n_not_converged} fits did NOT converge:")
        bad = all_results[all_results["converged"] == False]
        for _, r in bad.iterrows():
            level = r.get('level', 'unknown')
            domain = r.get('domain', '—')
            estimand = r.get('estimand', '—')
            print(f"    {level:10s} {domain:15s} {estimand:5s}")
    if n_unknown:
        print(f"  {n_unknown} fits had unknown convergence status (unverified).")

    print("\n" + "=" * 78)
    print(f"POOLED ESTIMANDS — Pyannote-VAD {SPLIT} (UEM-trimmed)")
    print("=" * 78)
    print(f"{'estimand':7s} {'treatment':9s} {'outcome':8s} {'n':>5s} "
          f"{'AME':>10s}  {'95% CI':>24s}")
    for r in pooled_results:
        ci = f"[{r['ci_low']:+.5f}, {r['ci_high']:+.5f}]" if r['ci_low'] is not None else "n/a"
        flag = "  *" if (r['ci_low'] is not None and 
                         (r['ci_low'] > 0 or r['ci_high'] < 0)) else ""
        conv_flag = "  [NOT CONVERGED]" if r.get("converged") is False else ""
        print(f"{r['estimand']:7s} {r['treatment']:9s} {r['outcome']:8s} "
              f"{r['n']:>5d} {r['ame']:>+10.5f}  {ci:>24s}{flag}{conv_flag}")

    print(f"\n  * = 95% CI excludes zero (statistically significant).")
    print("\n" + "=" * 78)
    print("END OF ANALYSIS")
    print("=" * 78)
