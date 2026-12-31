"""Balanced F-ratio (A_sep) from the F-ratio and the number of windows per speaker.

F_bal = (S_B / S_W) / (1 - sum_k p_k^2),  p_k = share of the windows of speaker k.

Usage: python features/compute_balanced_fratio.py FRATIO.csv RTTM_DIR [RTTM_DIR ...] OUT.csv
FRATIO.csv is the output of run_extract_B.py; RTTM_DIR holds one reference RTTM per recording.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract_A_fr_uemtrimmed as ex


def balance(windows):
    """1 - sum of squared window shares, over speakers with enough windows."""
    used = [n for n in windows if n >= ex.MIN_WIN]
    if len(used) < 2:
        return float("nan")
    return 1 - sum((n / sum(used)) ** 2 for n in used)


def main():
    fratio_csv, folders, out_csv = sys.argv[1], sys.argv[2:-1], sys.argv[-1]
    rows = []
    for folder in folders:
        for uri, speakers in ex.displace_m_recordings(folder):
            if len(speakers) < 2:
                continue
            regions = ex.single_speaker_regions(speakers)
            windows = sorted((len(ex.window_starts(r)) for r in regions.values()), reverse=True)
            rows.append({"uri": uri, "windows": " ".join(map(str, windows)), "balance": balance(windows)})
    fratio = pd.read_csv(fratio_csv, dtype={"uri": str})[["uri", "J_trace"]].rename(columns={"J_trace": "F_ratio"})
    table = pd.DataFrame(rows).merge(fratio, on="uri")
    table["F_bal"] = table["F_ratio"] / table["balance"]
    table[["uri", "windows", "F_ratio", "balance", "F_bal"]].to_csv(out_csv, index=False)
    print(f"{len(table)} recordings, {table.F_bal.notna().sum()} with a balanced F-ratio -> {out_csv}")


if __name__ == "__main__":
    main()
