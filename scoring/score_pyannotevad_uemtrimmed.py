"""Score the modular system on DIHARD-III with md-eval and merge the errors with the acoustic factors."""
import os
import re
import glob
import subprocess
import numpy as np
import pandas as pd

# --------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------

SPEECHBRAIN_DEV_DIR = "/mnt/raid0/data1/nikhil/projects/causal_analysis/pyannote_vad_dihard3_uem_trimmed_sys_rttm"
SPEECHBRAIN_EVAL_DIR = "/mnt/raid0/data1/nikhil/projects/causal_analysis/pyannote_vad_dihard3_uem_trimmed_sys_rttm_eval"


REF_RTTM_DEV  = "/mnt/raid0/data1/nikhil/projects/causal_analysis/uem_trimmed/dev_ref_trimmed.rttm"
REF_RTTM_EVAL = "/mnt/raid0/data1/nikhil/projects/causal_analysis/uem_trimmed/eval_ref_trimmed.rttm"


# md-eval-22.pl, from dscore
MDEVAL_BIN = "/mnt/raid0/data1/nikhil/projects/DiariZen/dscore/scorelib/md-eval-22.pl"


ORIGINAL_MATRIX_PATH = "/mnt/raid0/data1/nikhil/projects/causal_analysis/dihard3_acoustic_factors_uemtrimmed.csv"
OUTPUT_PATH = "/mnt/raid0/data1/nikhil/projects/causal_analysis/dihard3_pyannotevad_uemtrimmed_causal_matrix.csv"

COLLAR = 0.0
EPS = 1e-6

FILE_REO = re.compile(r'(?<=Speaker Diarization for).+(?=\*\*\*)')
SCORED_SPEAKER_REO = re.compile(r'(?<=SCORED SPEAKER TIME =)[\d.]+')
MISS_SPEAKER_REO = re.compile(r'(?<=MISSED SPEAKER TIME =)[\d.]+')
FA_SPEAKER_REO = re.compile(r'(?<=FALARM SPEAKER TIME =)[\d.]+')
ERROR_SPEAKER_REO = re.compile(r'(?<=SPEAKER ERROR TIME =)[\d.]+')


# 1. Join the system RTTMs of each split
def concatenate_rttms(rttm_dir, out_path):
    """Join all RTTMs of one split."""
    files = sorted(glob.glob(os.path.join(rttm_dir, "*.rttm")))
    if not files:
        raise FileNotFoundError(f"No .rttm files found in {rttm_dir}")
    print(f"  Concatenating {len(files)} RTTM files from {rttm_dir}")
    n_empty = 0
    with open(out_path, "w") as out:
        for f in files:
            with open(f) as fin:
                content = fin.read()
            if not content.strip():
                n_empty += 1
                continue
            if not content.endswith("\n"):
                content += "\n"
            out.write(content)
    if n_empty:
        print(f"  [NOTE] {n_empty} RTTM files were empty (no detected speech) — skipped.")
    return out_path


# --------------------------------------------------------------------
# 2. Run md-eval-22.pl and read miss, false alarm and confusion
# --------------------------------------------------------------------
def run_mdeval(ref_rttm, sys_rttm, split_name):
    """Run md-eval-22.pl and return its output."""

    cmd = [
    MDEVAL_BIN, "-af",
    "-r", ref_rttm,
    "-s", sys_rttm,
    "-c", str(COLLAR),
    ]
    print(f"  Running md-eval-22.pl for {split_name}: {' '.join(cmd)}")
    try:
        stdout = subprocess.check_output(cmd, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as e:
        stdout = e.output
    return stdout.decode("utf-8")


def parse_mdeval_output(stdout, split_name):
    """Read scored, miss, false-alarm and confusion time per recording."""
    file_ids = [m.strip() for m in FILE_REO.findall(stdout)]
    file_ids = [fid[2:] if fid.startswith("f=") else fid for fid in file_ids]

    scored = np.array([float(m) for m in SCORED_SPEAKER_REO.findall(stdout)])
    miss = np.array([float(m) for m in MISS_SPEAKER_REO.findall(stdout)])
    fa = np.array([float(m) for m in FA_SPEAKER_REO.findall(stdout)])
    error = np.array([float(m) for m in ERROR_SPEAKER_REO.findall(stdout)])

    lengths = {"file_ids": len(file_ids), "scored": len(scored),
               "miss": len(miss), "fa": len(fa), "error": len(error)}
    if len(set(lengths.values())) != 1:
        print(f"  [WARN] {split_name}: mismatched array lengths from regex "
              f"parsing: {lengths}. This means md-eval's output format did "
              f"not match what the regexes expect for at least one file — "
              f"inspect stdout manually before trusting results.")

    df = pd.DataFrame({
        "uri": file_ids,
        "scored_time": scored[:len(file_ids)],
        "miss_time": miss[:len(file_ids)],
        "fa_time": fa[:len(file_ids)],
        "error_time": error[:len(file_ids)],
    })
    # Drop the "ALL" row
    n_before = len(df)
    df = df[df["uri"] != "ALL"].reset_index(drop=True)
    print(f"  {split_name}: parsed {len(df)} per-file rows "
          f"({n_before - len(df)} 'ALL' aggregate row(s) dropped).")
    return df


# --------------------------------------------------------------------
# 3. Merge with the acoustic factors
# --------------------------------------------------------------------
def merge_with_acoustic_factors(scores_df, original_matrix_path):
    """Add the errors to the acoustic factors."""
    orig = pd.read_csv(original_matrix_path)
    acoustic_cols = ["uri", "split", "D", "A_ovl", "A_snr", "A_rev",
                      "A_spk", "A_sim"]
    acoustic_cols = [c for c in acoustic_cols if c in orig.columns]
    acoustic = orig[acoustic_cols].copy()

    merged = acoustic.merge(scores_df, on="uri", how="inner", validate="one_to_one")

    n_orig = len(acoustic)
    n_merged = len(merged)
    print(f"  Acoustic-factor rows: {n_orig}")
    print(f"  Scored rows matched:  {n_merged}")
    if n_merged != n_orig:
        missing = set(acoustic["uri"]) - set(merged["uri"])
        print(f"  [WARN] {n_orig - n_merged} recordings did not match. "
              f"Missing URIs (first 10): {sorted(missing)[:10]}")

    # Fractions of scored time, then clipped for Beta regression
    with np.errstate(invalid="ignore", divide="ignore"):
        merged["E_ms_raw"] = merged["miss_time"] / merged["scored_time"]
        merged["E_fa_raw"] = merged["fa_time"] / merged["scored_time"]
        merged["E_cf_raw"] = merged["error_time"] / merged["scored_time"]

    for col in ["E_ms_raw", "E_cf_raw"]:
        merged[col.replace("_raw", "")] = merged[col].clip(EPS, 1 - EPS)
    merged["E_fa"] = merged["E_fa_raw"].clip(EPS, 1 - EPS)

    merged["Y"] = merged["E_ms"] + merged["E_fa"] + merged["E_cf"]

    n_efa_nonzero = (merged["E_fa_raw"] > EPS).sum()

    print(f"  E_fa: {n_efa_nonzero}/{len(merged)} recordings show nonzero false alarms. " 
          f"Expected 0 under oracle VAD (E_fa ≡ 0 is a structural constraint).")

    return merged


def main():
    print("Scoring DiariZen output against reference RTTMs (direct md-eval-22.pl)...")


    sys_rttm_dev  = concatenate_rttms(SPEECHBRAIN_DEV_DIR,  "sys_dev_pyannotevad_uemtrimmed.rttm")
    sys_rttm_eval = concatenate_rttms(SPEECHBRAIN_EVAL_DIR, "sys_eval_pyannotevad_uemtrimmed.rttm")


    dev_stdout  = run_mdeval(REF_RTTM_DEV,  sys_rttm_dev,  "dev")
    eval_stdout = run_mdeval(REF_RTTM_EVAL, sys_rttm_eval, "eval")

    dev_scores = parse_mdeval_output(dev_stdout, "dev")
    eval_scores = parse_mdeval_output(eval_stdout, "eval")
    all_scores = pd.concat([dev_scores, eval_scores], ignore_index=True)
    print(f"  Total scored recordings: {len(all_scores)}")

    merged = merge_with_acoustic_factors(all_scores, ORIGINAL_MATRIX_PATH)
    merged.to_csv(OUTPUT_PATH, index=False)

    print(f"\nWrote {OUTPUT_PATH} ({len(merged)} rows).")
    print("\nSanity check — first 5 rows of E_ms/E_fa/E_cf/Y:")
    print(merged[["uri", "E_ms", "E_fa", "E_cf", "Y"]].head())


if __name__ == "__main__":
    main()
