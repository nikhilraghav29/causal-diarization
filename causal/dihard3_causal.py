"""DIHARD-III causal analysis with oracle VAD. Also provides evalue_analysis() for the two system scripts."""
import os
import warnings
import numpy as np
import pandas as pd
import networkx as nx

warnings.filterwarnings("ignore")

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(REPO, "data", "dihard3", "dihard3_oraclevad_uemtrimmed_causal_matrix.csv")
RESULTS_DIR = os.path.join(REPO, "results")

EPS = 1e-6                  # manuscript-stated DIHARD-III clipping
N_BOOTSTRAP = 200
CI_LEVEL = 0.95
REFERENCE_DOMAIN = "cts"
MIN_VARIANCE_TOL = 1e-8     # below this, a column is treated as constant


# --------------------------------------------------------------------
# 0. Load and prepare
# --------------------------------------------------------------------
def load_and_prepare(path):
    """Load the data and clip the errors into (0, 1)."""
    df = pd.read_csv(path)

    df = df[df["split"] == "dev"].copy().reset_index(drop=True)
    print(f"Restricted to dev split: {len(df)} recordings.")

    required = ["uri", "D", "A_ovl", "A_snr", "A_rev", "A_spk", "A_sim",
                "E_ms", "E_fa", "E_cf"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for col in ["E_ms", "E_cf"]:
        n_at_boundary = ((df[col] < EPS) | (df[col] > 1 - EPS)).sum()
        df[col] = df[col].clip(EPS, 1 - EPS)
        if n_at_boundary:
            print(f"  [{col}] {n_at_boundary} recordings clipped at boundary.")

    efa_is_degenerate = (
        np.allclose(df["E_fa"], 0.0) or
        np.allclose(df["E_fa"], EPS) or
        df["E_fa"].var() < MIN_VARIANCE_TOL
    )
    if efa_is_degenerate:
        print(f"  E_fa confirmed degenerate across all {len(df)} rows "
              f"(oracle VAD; raw values are 0.0, stored as EPS={EPS} after "
              f"pre-clipping). tau3 excluded from confirmatory estimands.")
    else:
        print("  [WARN] E_fa has non-trivial variance — tau3 degeneracy "
              "assumption should be re-checked before excluding it.")

    df["Y"] = df["E_ms"] + df["E_fa"] + df["E_cf"]

    df["D"] = df["D"].astype(str)
    if REFERENCE_DOMAIN not in df["D"].unique():
        raise ValueError(
            f"Reference domain '{REFERENCE_DOMAIN}' not found in D column. "
            f"Available: {sorted(df['D'].unique())}"
        )

    return df


# --------------------------------------------------------------------
# 1. Causal graph
# --------------------------------------------------------------------
def build_graph():
    """Causal graph."""
    edges = [
        ("D", "A_ovl"), ("D", "A_snr"), ("D", "A_rev"),
        ("D", "A_spk"), ("D", "A_sim"),
        ("A_spk", "A_sim"),
        ("A_ovl", "E_ms"),           # tau1
        ("A_snr", "E_cf"),           # tau2
        ("A_rev", "E_cf"),           # tau4
        ("A_sim", "E_cf"),           # tau5
        ("A_snr", "E_ms"),
        ("A_spk", "E_cf"),
        ("E_ms", "Y"), ("E_fa", "Y"), ("E_cf", "Y"),   # deterministic sum
    ]
    g = nx.DiGraph(edges)
    g.add_node("E_fa")  # ensure present even though it has no in-edges
    return g


ESTIMANDS = [
    {"name": "tau1", "treatment": "A_ovl", "outcome": "E_ms", "adjustment_extra": []},
    {"name": "tau2", "treatment": "A_snr", "outcome": "E_cf", "adjustment_extra": []},
    {"name": "tau4", "treatment": "A_rev", "outcome": "E_cf", "adjustment_extra": []},
    {"name": "tau5", "treatment": "A_sim", "outcome": "E_cf", "adjustment_extra": ["A_spk"]},
]


# --------------------------------------------------------------------
# 2. Identification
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
        # older networkx: is_d_separator was named d_separated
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


def confirm_adjustment_sets(graph):
    """Check the adjustment set of each estimand."""
    print("\n" + "=" * 78)
    print("STEP 1 — Identification: validate manuscript adjustment sets")
    print("=" * 78)
    for est in ESTIMANDS:
        expected = sorted(set(["D"] + est["adjustment_extra"]))
        valid = is_valid_backdoor_set(graph, est["treatment"], est["outcome"], expected)

        dowhy_choice = get_backdoor_set_dowhy(graph, est["treatment"], est["outcome"])
        agrees = sorted(dowhy_choice) == expected

        flag = "OK" if valid else "INVALID — not a backdoor set for this graph"
        note = "" if agrees else f"  (DoWhy independently found {sorted(dowhy_choice)} — also valid, informational only)"
        print(f"  {est['name']:5s} {est['treatment']:6s} -> {est['outcome']:5s} "
              f"manuscript adjustment={expected}  [{flag}]{note}")

        if not valid:
            raise RuntimeError(
                f"{est['name']}: manuscript adjustment set {expected} does NOT "
                f"satisfy the backdoor criterion on this graph. Resolve before "
                f"proceeding — estimation below assumes it does."
            )


# --------------------------------------------------------------------
# 3. Beta regression mechanism class
# --------------------------------------------------------------------
def _make_beta_regression_model():
    """Beta regression as a DoWhy model class."""
    import dowhy.gcm as gcm

    class BetaRegressionModel(gcm.ml.PredictionModel):
        """Beta regression for DoWhy (numeric parents only)."""
        def __init__(self):
            self._res = None
            self._ols = None

        def fit(self, X, Y):
            import statsmodels.api as sm
            from statsmodels.othermod.betareg import BetaModel
            X = np.asarray(X, dtype=float)
            y = np.clip(np.asarray(Y, dtype=float).ravel(), EPS, 1 - EPS)
            Xc = sm.add_constant(X, has_constant="add")
            try:
                self._res = BetaModel(y, Xc).fit(disp=0)
            except Exception:
                self._res = None
                self._ols = np.linalg.lstsq(Xc, y, rcond=None)[0]

        def predict(self, X):
            import statsmodels.api as sm
            X = np.asarray(X, dtype=float)
            Xc = sm.add_constant(X, has_constant="add")
            if self._res is not None:
                return self._res.predict(Xc).reshape(-1, 1)
            return (Xc @ self._ols).reshape(-1, 1)

        def clone(self):
            return BetaRegressionModel()

    return BetaRegressionModel


# --------------------------------------------------------------------
# 4. Confirmatory estimation
# --------------------------------------------------------------------
def build_design_matrix(df, treatment, extra_adjustment, domain_dummies):
    """Design matrix: treatment, extra adjusters, domain dummies."""
    cols = [treatment] + list(extra_adjustment)
    X = df[cols].to_numpy(dtype=float)
    if domain_dummies is not None and domain_dummies.shape[1] > 0:
        X = np.hstack([X, domain_dummies])
    return X


def make_domain_dummies(df, reference=REFERENCE_DOMAIN):
    """Domain dummies with a fixed reference domain."""
    dummies = pd.get_dummies(df["D"], prefix="D", dtype=float)
    ref_col = f"D_{reference}"
    if ref_col not in dummies.columns:
        raise ValueError(f"Reference column {ref_col} not found in dummies.")
    dummies = dummies.drop(columns=[ref_col])
    return dummies


def _fit_beta_once(y, Xc, method=None, maxiter=100, start_params=None):
    """One Beta regression fit."""
    from statsmodels.othermod.betareg import BetaModel
    kwargs = dict(disp=0, maxiter=maxiter)
    if method is not None:
        kwargs["method"] = method
    if start_params is not None:
        kwargs["start_params"] = start_params
    res = BetaModel(y, Xc).fit(**kwargs)
    converged = res.mle_retvals.get("converged", None) if hasattr(res, "mle_retvals") else None
    return res, converged


def fit_beta_ame(df, treatment, outcome, extra_adjustment, use_domain_dummies,
                  verbose=True):
    """Beta regression and average marginal effect (AME) of the treatment."""
    import statsmodels.api as sm

    domain_dummies = make_domain_dummies(df) if use_domain_dummies else None
    X = build_design_matrix(df, treatment, extra_adjustment, domain_dummies)
    y = df[outcome].to_numpy(dtype=float)
    Xc = sm.add_constant(X, has_constant="add")

    # Attempt 1: default optimizer
    try:
        res, converged = _fit_beta_once(y, Xc)
    except Exception as e:
        return None, None, False, f"fit failed: {type(e).__name__}: {e}"

    fitted_Xc = Xc          # design matrix matching whichever fit "won"
    beta1_scale = 1.0

    if converged is False:
        # Attempt 2: BFGS, more iterations, warm-started from attempt 1
        try:
            res2, converged2 = _fit_beta_once(
                y, Xc, method="bfgs", maxiter=500, start_params=res.params)
            if converged2:
                if verbose:
                    print(f"    [convergence] recovered via BFGS retry "
                          f"(treatment={treatment}, outcome={outcome}).")
                res, converged = res2, converged2
        except Exception:
            pass

    if converged is False:
        treat_col = 1  # column 0 is the constant from sm.add_constant
        mean_t = Xc[:, treat_col].mean()
        std_t = Xc[:, treat_col].std()
        if std_t > 0:
            Xc_std = Xc.copy()
            Xc_std[:, treat_col] = (Xc[:, treat_col] - mean_t) / std_t
            try:
                res3, converged3 = _fit_beta_once(
                    y, Xc_std, method="bfgs", maxiter=500)
                if converged3:
                    if verbose:
                        print(f"    [convergence] recovered via standardized-"
                              f"treatment retry (treatment={treatment}, "
                              f"outcome={outcome}).")
                    res, converged = res3, converged3
                    fitted_Xc = Xc_std
                    beta1_scale = std_t
            except Exception:
                pass

    beta1 = res.params[1] / beta1_scale        # rescaled to treatment's original units
    mu_hat = res.predict(fitted_Xc)            # predict on the design the model actually saw
    ame = float(np.mean(beta1 * mu_hat * (1 - mu_hat)))
    return beta1, ame, converged, res


def bootstrap_ame(df, treatment, outcome, extra_adjustment, use_domain_dummies,
                   B=N_BOOTSTRAP, seed=RANDOM_SEED):
    """Percentile bootstrap interval of the AME."""
    rng = np.random.default_rng(seed)
    n = len(df)
    ames = []
    n_failed = 0
    n_nonconverged = 0
    for _ in range(B):
        idx = rng.integers(0, n, size=n)
        resampled = df.iloc[idx].reset_index(drop=True)
        if use_domain_dummies and resampled["D"].nunique() < df["D"].nunique():
            n_failed += 1
            continue
        _, ame, converged, res = fit_beta_ame(resampled, treatment, outcome,
                                               extra_adjustment, use_domain_dummies,
                                               verbose=False)
        if ame is None or not np.isfinite(ame):
            n_failed += 1
            continue
        if converged is False:
            n_nonconverged += 1
            continue
        ames.append(ame)

    total_excluded = n_failed + n_nonconverged
    if len(ames) < B * 0.5:
        return None, None, total_excluded, n_nonconverged  # too many exclusions to trust the CI
    lo = float(np.percentile(ames, (1 - CI_LEVEL) / 2 * 100))
    hi = float(np.percentile(ames, (1 + CI_LEVEL) / 2 * 100))
    return lo, hi, total_excluded, n_nonconverged


# --------------------------------------------------------------------
# 4b. E-value sensitivity
# --------------------------------------------------------------------
def _rr_to_evalue(rr):
    """E-value of a risk ratio."""
    if rr < 1:
        rr = 1.0 / rr
    return rr + np.sqrt(rr * (rr - 1.0))


def evalue_for_estimand(df, treatment, outcome, extra_adjustment, ame, ci_low, ci_high):
    """E-values from the 10th-to-90th percentile risk ratio."""
    import statsmodels.api as sm

    sub = df.dropna(subset=[treatment, outcome, "D"] + list(extra_adjustment)).copy()

    domain_dummies = make_domain_dummies(sub)
    X = build_design_matrix(sub, treatment, extra_adjustment, domain_dummies)
    y = sub[outcome].to_numpy(dtype=float)
    Xc = sm.add_constant(X, has_constant="add")

    _, converged = _fit_beta_once(y, Xc)
    if converged is False:
        # Second attempt with another optimizer
        try:
            res, converged = _fit_beta_once(y, Xc, method="bfgs", maxiter=500)
        except Exception:
            return None
    else:
        res, _ = _fit_beta_once(y, Xc)

    treat_vals = sub[treatment].to_numpy(dtype=float)
    t_mean, t_sd = treat_vals.mean(), treat_vals.std()
    t_lo = float(np.percentile(treat_vals, 10))
    t_hi = float(np.percentile(treat_vals, 90))

    col_means = Xc.mean(axis=0)
    row_lo = col_means.copy()
    row_hi = col_means.copy()
    # column 0 is the constant; column 1 is the treatment
    row_lo[1] = t_lo
    row_hi[1] = t_hi

    mu_lo = float(res.predict(row_lo.reshape(1, -1))[0])
    mu_hi = float(res.predict(row_hi.reshape(1, -1))[0])

    if mu_lo <= 0 or mu_hi <= 0:
        return None
    rr_point = mu_hi / mu_lo

    evalue_point = _rr_to_evalue(rr_point)

    null_limit = ci_high if abs(ci_high) < abs(ci_low) else ci_low
    if ame == 0:
        rr_limit = 1.0
    else:
        log_rr_point = np.log(rr_point)
        rr_limit = np.exp(log_rr_point * (null_limit / ame))
    evalue_limit = _rr_to_evalue(rr_limit) if rr_limit > 0 else None

    return {
        "treatment": treatment, "outcome": outcome,
        "t_mean": t_mean, "t_sd": t_sd, "t_lo_p10": t_lo, "t_hi_p90": t_hi,
        "mu_lo": mu_lo, "mu_hi": mu_hi,
        "rr_point": rr_point, "evalue_point": evalue_point,
        "rr_limit": rr_limit, "evalue_limit": evalue_limit,
        "null_limit": null_limit,
    }


def evalue_analysis(df, estimands, pooled_results):
    """E-values of all significant pooled estimands."""
    print("\n" + "=" * 78)
    print("STEP 3b — E-value sensitivity (Sec. VI.E)")
    print("=" * 78)
    print("  10th-90th percentile risk-ratio contrast; U_ann framing per Sec. IV G.")
    print("  Reported only for estimands whose 95% CI excludes zero.")

    pooled_by_name = {r["estimand"]: r for r in pooled_results}
    rows = []
    for est in estimands:
        name = est["name"]
        r = pooled_by_name.get(name)
        if r is None or r["ci_low"] is None:
            continue
        excludes_zero = (r["ci_low"] > 0) or (r["ci_high"] < 0)
        if not excludes_zero:
            print(f"  {name}: skipped (CI includes zero; E-value not "
                  f"informative for a null effect).")
            continue

        ev = evalue_for_estimand(df, est["treatment"], est["outcome"],
                                 est["adjustment_extra"], r["ame"],
                                 r["ci_low"], r["ci_high"])
        if ev is None:
            print(f"  {name}: E-value computation failed.")
            continue

        print(f"  {name}: {est['treatment']} -> {est['outcome']}")
        print(f"    treatment p10={ev['t_lo_p10']:.3f} p90={ev['t_hi_p90']:.3f} "
              f"(mean={ev['t_mean']:.3f}, SD={ev['t_sd']:.3f}); "
              f"mu(p10)={ev['mu_lo']:.5f} mu(p90)={ev['mu_hi']:.5f}")
        print(f"    RR (p10->p90 contrast) = {ev['rr_point']:.4f}")
        print(f"    E-value (point estimate) = {ev['evalue_point']:.3f}")
        if ev["evalue_limit"] is not None:
            print(f"    E-value (CI limit nearest null) = {ev['evalue_limit']:.3f}")
        rows.append({"estimand": name, **ev})

    return rows


# --------------------------------------------------------------------
# 5. Degenerate-cell checks
# --------------------------------------------------------------------
def has_variance(series, tol=MIN_VARIANCE_TOL):
    """True if the column varies enough to be used in a regression."""
    s = series.dropna()
    return len(s) >= 2 and float(np.var(s)) > tol


def pooled_estimation(df, estimands):
    """AME of each estimand over all domains."""
    print("\n" + "=" * 78)
    print("STEP 2 — Pooled estimation (all domains, D as fixed effect)")
    print("=" * 78)
    results = []
    for est in estimands:
        name, treatment, outcome = est["name"], est["treatment"], est["outcome"]
        extra = est["adjustment_extra"]
        cols_needed = [treatment, outcome, "D"] + extra
        sub = df.dropna(subset=cols_needed).copy()
        n_dropped = len(df) - len(sub)

        if not has_variance(sub[treatment]):
            print(f"  {name}: SKIPPED — treatment {treatment} has no variance "
                  f"in the estimation sample.")
            continue

        beta1, ame, converged, res = fit_beta_ame(sub, treatment, outcome, extra,
                                                   use_domain_dummies=True)
        if ame is None:
            print(f"  {name}: FIT FAILED — {res}")
            continue
        if converged is False:
            print(f"  {name}: [WARN] point-estimate fit did NOT converge — "
                  f"treat this AME with caution, do not report without "
                  f"re-checking (e.g. different starting values, or "
                  f"simplifying the design matrix).")

        lo, hi, n_excluded_boot, n_nonconverged_boot = bootstrap_ame(
            sub, treatment, outcome, extra, use_domain_dummies=True)
        ci_str = f"[{lo:+.5f}, {hi:+.5f}]" if lo is not None else "CI unavailable"
        excludes_zero = lo is not None and ((lo > 0) or (hi < 0))

        print(f"  {name}: {treatment} -> {outcome}  (n={len(sub)}, "
              f"{n_dropped} dropped for missing values)")
        print(f"    AME={ame:+.5f}   95% CI={ci_str}"
              f"{'  *excludes 0*' if excludes_zero else ''}"
              f"   [{n_excluded_boot}/{N_BOOTSTRAP} bootstrap resamples excluded"
              f" ({n_nonconverged_boot} for non-convergence)]"
              f"{'  [POINT ESTIMATE NOT CONVERGED]' if converged is False else ''}")

        results.append({
            "level": "pooled", "domain": "ALL", "estimand": name,
            "treatment": treatment, "outcome": outcome, "n": len(sub),
            "beta1": beta1, "ame": ame, "ci_low": lo, "ci_high": hi,
            "converged": converged,
        })
    return results


def per_domain_estimation(df, estimands):
    """AME of each estimand within each domain."""
    print("\n" + "=" * 78)
    print("STEP 3 — Per-domain estimation (no domain dummies; single stratum)")
    print("=" * 78)
    results = []
    domains = sorted(df["D"].unique())

    for domain in domains:
        dsub_full = df[df["D"] == domain]
        print(f"\n  --- domain: {domain} (N={len(dsub_full)}) ---")

        for est in estimands:
            name, treatment, outcome = est["name"], est["treatment"], est["outcome"]
            base_extra = list(est["adjustment_extra"])

            cols_needed = [treatment, outcome] + base_extra
            sub = dsub_full.dropna(subset=cols_needed).copy()

            if len(sub) < 5:
                print(f"    {name}: SKIPPED — only {len(sub)} usable rows.")
                continue
            if not has_variance(sub[treatment]):
                print(f"    {name}: SKIPPED — {treatment} constant in "
                      f"{domain} (e.g. audiobooks/A_ovl, single-speaker "
                      f"domains/A_sim).")
                continue
            if not has_variance(sub[outcome]):
                print(f"    {name}: SKIPPED — {outcome} constant in {domain}.")
                continue

            extra = list(base_extra)
            if "A_spk" in extra and not has_variance(sub["A_spk"]):
                extra.remove("A_spk")
                print(f"    {name}: A_spk constant in {domain} — dropped "
                      f"from within-domain adjustment set (flagged).")

            beta1, ame, converged, res = fit_beta_ame(sub, treatment, outcome, extra,
                                                       use_domain_dummies=False)
            if ame is None:
                print(f"    {name}: FIT FAILED — {res}")
                continue
            if converged is False:
                print(f"    {name}: [WARN] point-estimate fit did NOT "
                      f"converge in {domain} — treat with caution.")

            lo, hi, n_excluded_boot, n_nonconverged_boot = bootstrap_ame(
                sub, treatment, outcome, extra, use_domain_dummies=False)
            ci_str = f"[{lo:+.5f}, {hi:+.5f}]" if lo is not None else "CI unavailable"
            excludes_zero = lo is not None and ((lo > 0) or (hi < 0))

            print(f"    {name}: {treatment} -> {outcome}  (n={len(sub)})  "
                  f"AME={ame:+.5f}  95% CI={ci_str}"
                  f"{'  *' if excludes_zero else ''}"
                  f"{'  [NOT CONVERGED]' if converged is False else ''}")

            results.append({
                "level": "per_domain", "domain": domain, "estimand": name,
                "treatment": treatment, "outcome": outcome, "n": len(sub),
                "beta1": beta1, "ame": ame, "ci_low": lo, "ci_high": hi,
                "adjustment_used": extra, "converged": converged,
            })

    return results


# --------------------------------------------------------------------
# 6. Falsification
# --------------------------------------------------------------------
def falsify(graph, df):
    """Graph falsification test with permuted graphs."""
    from dowhy.gcm.falsify import falsify_graph

    print("\n" + "=" * 78)
    print("STEP 4 — Graph falsification")
    print("=" * 78)
    excluded = {"Y", "E_fa"}
    print(f"  Excluding from falsification subgraph: {sorted(excluded)}")
    print(f"    Y: deterministic sum, would register as unfaithfulness.")
    print(f"    E_fa: identically zero, breaks local Markov condition tests.")

    sub_nodes = [n for n in graph.nodes if n not in excluded]
    subgraph = graph.subgraph(sub_nodes).copy()

    sub_df = df[sub_nodes].dropna()
    n_dropped = len(df) - len(sub_df)
    print(f"  Complete-case subset for falsification: n={len(sub_df)} "
          f"({n_dropped} dropped for missing A_sim).")

    result = falsify_graph(subgraph, sub_df,
                           n_permutations=100,
                           show_progress_bar=False,
                           suggestions=False)
    print(result)

    print("\n  Underlying result object (for precise reporting):")
    try:
        for k, v in vars(result).items():
            print(f"    {k}: {v}")
    except TypeError:
        print(f"    (not a plain object) dir(): {[a for a in dir(result) if not a.startswith('_')]}")
        print(f"    repr: {repr(result)}")
    return result


# --------------------------------------------------------------------
# 7. GCM fit + evaluate
# --------------------------------------------------------------------
def fit_and_evaluate_gcm(graph, df):
    """Fit the causal mechanisms and evaluate them."""
    from dowhy import gcm

    print("\n" + "=" * 78)
    print("STEP 5 — GCM: fit and evaluate mechanism adequacy")
    print("=" * 78)
    print("  Using auto-assignment as baseline (empirical dist. for roots,")
    print("  ANM for non-roots). E_fa is a zero-variance node: assigned an")
    print("  explicit EmpiricalDistribution to avoid a degenerate ANM fit.")

    scm = gcm.StructuralCausalModel(graph)
    scm.set_causal_mechanism("E_fa", gcm.EmpiricalDistribution())

    all_nodes = list(graph.nodes)
    fit_df = df.dropna(subset=all_nodes)
    n_dropped = len(df) - len(fit_df)
    print(f"  Complete-case subset for GCM fit: n={len(fit_df)} "
          f"({n_dropped} dropped for missing A_sim).")

    summary = gcm.auto.assign_causal_mechanisms(scm, fit_df)
    print(summary)

    gcm.fit(scm, fit_df)

    print("\n  Model evaluation (CRPS per node, ANM assumption, KL)")
    print("  NOTE: evaluate_causal_structure=False here deliberately —")
    print("  evaluate_causal_model()'s built-in falsification runs on the")
    print("  FULL graph (including Y and the degenerate E_fa) with different")
    print("  defaults (50 permutations, significance 0.2) than Step 4's")
    print("  falsify() call above (100 permutations, significance 0.05, Y/E_fa")
    print("  excluded). Running both would print two disagreeing falsification")
    print("  verdicts for what looks like 'the same' test. Step 4's result is")
    print("  the one reported in Sec. VI.B; this mechanism/KL evaluation below")
    print("  answers a different question (is Beta regression a good fit for")
    print("  E_ms/E_cf?), not graph correctness.")
    evaluation = gcm.evaluate_causal_model(
        scm, fit_df,
        compare_mechanism_baselines=True,
        evaluate_invertibility_assumptions=True,
        evaluate_causal_structure=False,
    )
    print(evaluation)
    return scm


# --------------------------------------------------------------------
# 8. Compositional analysis
# --------------------------------------------------------------------
def compositional_analysis(df, estimands, pooled_results):
    """Effect on the total error and on the shares of miss, false alarm and confusion."""
    print("\n" + "=" * 78)
    print("STEP 6 — Compositional analysis (Sec. VI.D)")
    print("=" * 78)
    print("  E_fa = 0 throughout; composition collapses to pi_ms = E_ms / Y.")

    pooled_by_name = {r["estimand"]: r for r in pooled_results}
    rows = []

    for est in estimands:
        name = est["name"]
        treatment, outcome = est["treatment"], est["outcome"]
        extra = est["adjustment_extra"]
        r = pooled_by_name.get(name)

        cols_needed = [treatment, "E_ms", "E_cf", "Y", "D"] + extra
        sub = df.dropna(subset=cols_needed).copy()

        if not has_variance(sub[treatment]):
            continue

        # Clip Y into (EPS, 1-EPS) for Beta regression
        sub["Y_clipped"] = sub["Y"].clip(EPS, 1 - EPS)

        sub["pi_ms"] = (sub["E_ms"] / sub["Y"]).clip(EPS, 1 - EPS)

        print(f"\n  {name}: {treatment}")

        # (a) Beta regression on Y (total DER)
        beta1_y, ame_y, conv_y, _ = fit_beta_ame(
            sub, treatment, "Y_clipped", extra, use_domain_dummies=True)
        lo_y, hi_y, excl_y, nc_y = bootstrap_ame(
            sub, treatment, "Y_clipped", extra, use_domain_dummies=True)
        ci_y = f"[{lo_y:+.5f}, {hi_y:+.5f}]" if lo_y is not None else "n/a"
        excl_zero_y = lo_y is not None and ((lo_y > 0) or (hi_y < 0))

        print(f"    Y (total DER):   AME={ame_y:+.5f}  95% CI={ci_y}"
              f"{'  *' if excl_zero_y else ''}")

        # (b) Beta regression on pi_ms (miss share of total)
        beta1_pi, ame_pi, conv_pi, _ = fit_beta_ame(
            sub, treatment, "pi_ms", extra, use_domain_dummies=True)
        lo_pi, hi_pi, excl_pi, nc_pi = bootstrap_ame(
            sub, treatment, "pi_ms", extra, use_domain_dummies=True)
        ci_pi = f"[{lo_pi:+.5f}, {hi_pi:+.5f}]" if lo_pi is not None else "n/a"
        excl_zero_pi = lo_pi is not None and ((lo_pi > 0) or (hi_pi < 0))

        print(f"    pi_ms (miss share): AME={ame_pi:+.5f}  95% CI={ci_pi}"
              f"{'  *' if excl_zero_pi else ''}")

        # Interpretation
        if excl_zero_y and excl_zero_pi:
            interp = "increases total error AND shifts composition"
        elif excl_zero_y and not excl_zero_pi:
            interp = "increases total error, composition unchanged"
        elif not excl_zero_y and excl_zero_pi:
            interp = "redistributes error, total unchanged"
        else:
            interp = "no detectable effect on total or composition"
        print(f"    Interpretation: {interp}")

        rows.append({
            "estimand": name, "treatment": treatment,
            "ame_Y": ame_y, "ci_low_Y": lo_y, "ci_high_Y": hi_y,
            "excl_zero_Y": excl_zero_y, "converged_Y": conv_y,
            "ame_pi_ms": ame_pi, "ci_low_pi_ms": lo_pi, "ci_high_pi_ms": hi_pi,
            "excl_zero_pi_ms": excl_zero_pi, "converged_pi_ms": conv_pi,
            "interpretation": interp,
        })

    return rows


# --------------------------------------------------------------------
# Main
# --------------------------------------------------------------------
def main():
    print("Loading DIHARD-III causal matrix...")
    df = load_and_prepare(DATA_PATH)
    print(f"Loaded {df.shape[0]} recordings, {df.shape[1]} columns.")
    print(f"Domains: {sorted(df['D'].unique())}")
    print(f"Reference domain: {REFERENCE_DOMAIN}")
    print(f"A_sim missing (single-speaker recordings): {df['A_sim'].isna().sum()}")

    graph = build_graph()
    print("\nGraph edges:")
    for u, v in graph.edges:
        print(f"    {u} -> {v}")

    confirm_adjustment_sets(graph)

    pooled_results = pooled_estimation(df, ESTIMANDS)
    domain_results = per_domain_estimation(df, ESTIMANDS)

    evalue_results = evalue_analysis(df, ESTIMANDS, pooled_results)
    comp_results = compositional_analysis(df, ESTIMANDS, pooled_results)

    falsify(graph, df)
    fit_and_evaluate_gcm(graph, df)

    # combined summary, saved for figure-building (forest plot, etc.)
    all_results = pd.DataFrame(pooled_results + domain_results)
    out_path = os.path.join(RESULTS_DIR, "dihard3_estimation_results.csv")
    all_results.to_csv(out_path, index=False)

    if evalue_results:
        ev_path = os.path.join(RESULTS_DIR, "dihard3_evalues.csv")
        pd.DataFrame(evalue_results).to_csv(ev_path, index=False)
        print(f"\nE-value results written to: {ev_path}")

    if comp_results:
        comp_path = os.path.join(RESULTS_DIR, "dihard3_compositional.csv")
        pd.DataFrame(comp_results).to_csv(comp_path, index=False)
        print(f"Compositional results written to: {comp_path}")

    print("\n" + "=" * 78)
    print("SUMMARY — convergence")
    print("=" * 78)
    n_total = len(all_results)
    n_converged = int((all_results["converged"] == True).sum())
    n_not_converged = int((all_results["converged"] == False).sum())
    n_unknown = n_total - n_converged - n_not_converged
    print(f"  {n_converged}/{n_total} point-estimate fits converged.")
    if n_not_converged:
        print(f"  [WARN] {n_not_converged} fits did NOT converge — listed below, "
              f"do not report these without re-checking:")
        bad = all_results[all_results["converged"] == False]
        for _, r in bad.iterrows():
            print(f"    {r['level']:10s} {r['domain']:10s} {r['estimand']:5s} "
                  f"AME={r['ame']:+.5f}")
    if n_unknown:
        print(f"  {n_unknown} fits had unknown convergence status "
              f"(mle_retvals unavailable) — treat as unverified.")

    print("\n" + "=" * 78)
    print("SUMMARY — pooled estimands")
    print("=" * 78)
    print(f"{'estimand':7s} {'treatment':9s} {'outcome':8s} {'n':>5s} "
          f"{'AME':>10s}  {'95% CI':>24s}")
    for r in pooled_results:
        ci = f"[{r['ci_low']:+.5f}, {r['ci_high']:+.5f}]" if r['ci_low'] is not None else "n/a"
        flag = "  *" if (r['ci_low'] is not None and (r['ci_low'] > 0 or r['ci_high'] < 0)) else ""
        conv_flag = "  [NOT CONVERGED]" if r.get("converged") is False else ""
        print(f"{r['estimand']:7s} {r['treatment']:9s} {r['outcome']:8s} "
              f"{r['n']:>5d} {r['ame']:>+10.5f}  {ci:>24s}{flag}{conv_flag}")

    print(f"\nFull pooled + per-domain results written to: {out_path}")
    print("  * = 95% CI excludes zero.")


if __name__ == "__main__":
    main()
