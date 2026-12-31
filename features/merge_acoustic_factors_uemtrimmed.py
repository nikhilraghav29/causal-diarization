"""Merge all DIHARD-III acoustic factors into one table."""
import pandas as pd

ORIGINAL_MATRIX = "/mnt/raid0/data1/nikhil/projects/causal_analysis/dihard3_causal_matrix_v2.csv"
RTTM_FEATURES = "/mnt/raid0/data1/nikhil/projects/causal_analysis/dihard3/metadata/all_domains_with_rttm_features_uemtrimmed.csv"
ASIM_FEATURES = "/mnt/raid0/data1/nikhil/projects/causal_analysis/dihard3_A_sim_uemtrimmed.csv"
BROUHAHA_FEATURES = "/mnt/raid0/data1/nikhil/projects/causal_analysis/dihard3/metadata/brouhaha_features_uemtrimmed.csv"

OUTPUT_PATH = "/mnt/raid0/data1/nikhil/projects/causal_analysis/dihard3_acoustic_factors_uemtrimmed.csv"


def main():
    base = pd.read_csv(ORIGINAL_MATRIX)[["uri", "split", "D"]].copy()
    print(f"Base (uri, split, D): {len(base)} rows")

    rttm = pd.read_csv(RTTM_FEATURES)[["uri", "A_ovl_rttm", "A_spk_rttm", "A_trn"]].rename(
        columns={"A_ovl_rttm": "A_ovl", "A_spk_rttm": "A_spk"})
    print(f"RTTM features (A_ovl, A_spk, A_trn): {len(rttm)} rows")

    asim = pd.read_csv(ASIM_FEATURES)[["uri", "A_sim"]].copy()
    print(f"A_sim: {len(asim)} rows, {asim['A_sim'].isna().sum()} NaN (single-speaker)")

    brouhaha = pd.read_csv(BROUHAHA_FEATURES)[["uri", "A_snr", "A_rev"]].copy()
    print(f"Brouhaha (A_snr, A_rev): {len(brouhaha)} rows")

    merged = base.merge(rttm, on="uri", how="left", validate="one_to_one")
    merged = merged.merge(asim, on="uri", how="left", validate="one_to_one")
    merged = merged.merge(brouhaha, on="uri", how="left", validate="one_to_one")

    print(f"\nFinal merged: {len(merged)} rows")

    n_dup = len(merged) - merged["uri"].nunique()
    print(f"Duplicate URIs: {n_dup}  {'[OK]' if n_dup == 0 else '[FAIL]'}")

    expected_n = 513
    print(f"Row count: {len(merged)} (expected {expected_n})  "
          f"{'[OK]' if len(merged) == expected_n else '[WARN]'}")

    for col in ["A_ovl", "A_spk", "A_trn", "A_snr", "A_rev"]:
        n_missing = merged[col].isna().sum()
        flag = "[OK]" if n_missing == 0 else f"[WARN] {n_missing} missing"
        print(f"  {col}: {n_missing} missing  {flag}")

    n_asim_missing = merged["A_sim"].isna().sum()
    print(f"  A_sim: {n_asim_missing} missing "
          f"{'[OK, matches single-speaker exclusion]' if n_asim_missing == 31 else '[WARN — expected 31]'}")

    merged.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved: {OUTPUT_PATH}")
    print("\nNOTE: this file has acoustic factors only. E_ms/E_fa/E_cf/Y are")
    print("NOT yet included -- those require re-running diarization inference")
    print("on the UEM-trimmed audio, which has not been done yet.")

    print("\nSummary of merged acoustic factors:")
    print(merged[["A_ovl", "A_spk", "A_trn", "A_sim", "A_snr", "A_rev"]].describe())


if __name__ == "__main__":
    main()
