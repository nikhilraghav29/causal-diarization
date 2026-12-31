"""Score the modular system on DISPLACE-M with md-eval."""
import subprocess
import re
import csv
from pathlib import Path

# --------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------
HYP_RTTM_DIR = Path("/mnt/raid0/data1/nikhil/projects/causal_analysis/pyannote_vad_displace_m_dev_sys_rttm_scpna")
REF_RTTM_DIR = Path("/mnt/raid0/data1/nikhil/projects/multi_kernel_learning/Track_1_SD_DevData_1/Track_1_SD_DevData_1/Hindi/data/rttm")
OUTPUT_CSV = Path("/mnt/raid0/data1/nikhil/projects/causal_analysis/displace_m_pyannote_scpna_der_scores.csv")

MD_EVAL_PL = Path("/mnt/raid0/data1/nikhil/projects/DiariZen/dscore/scorelib/md-eval-22.pl")

OUTPUT_CSV = Path("/mnt/raid0/data1/nikhil/projects/causal_analysis/displace_m_pyannote_scpna_der_scores.csv")

COLLAR = "0.0"

REF_SUFFIX = "_SPEAKER"
HYP_SUFFIX = "_output"

# --------------------------------------------------------------------
# Parsing patterns for md-eval-22.pl's raw stdout
# --------------------------------------------------------------------
SCORED_RE = re.compile(r"SCORED SPEAKER TIME\s*=\s*([\d.]+)\s*secs")
MISSED_RE = re.compile(r"MISSED SPEAKER TIME\s*=\s*([\d.]+)\s*secs")
FALARM_RE = re.compile(r"FALARM SPEAKER TIME\s*=\s*([\d.]+)\s*secs")
SPKERR_RE = re.compile(r"SPEAKER ERROR TIME\s*=\s*([\d.]+)\s*secs")
DER_RE = re.compile(r"OVERALL SPEAKER DIARIZATION ERROR\s*=\s*([\d.]+)\s*percent")


def score_recording(rec_id, ref_path, hyp_path):
    """Score one recording with md-eval."""
    cmd = [
        "perl", str(MD_EVAL_PL),
        "-r", str(ref_path),
        "-s", str(hyp_path),
        "-c", COLLAR,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    stdout = result.stdout

    scored_m = SCORED_RE.search(stdout)
    missed_m = MISSED_RE.search(stdout)
    falarm_m = FALARM_RE.search(stdout)
    spkerr_m = SPKERR_RE.search(stdout)
    der_m = DER_RE.search(stdout)

    if not all([scored_m, missed_m, falarm_m, spkerr_m, der_m]):
        print(f"Failed to parse output for {rec_id}. stderr: {result.stderr.strip()}")
        return None

    scored = float(scored_m.group(1))
    missed = float(missed_m.group(1))
    falarm = float(falarm_m.group(1))
    spkerr = float(spkerr_m.group(1))
    der_pct = float(der_m.group(1))

    if scored == 0:
        print(f"Skipped {rec_id}: SCORED SPEAKER TIME is zero")
        return None

    e_ms = missed / scored
    e_fa = falarm / scored
    e_cf = spkerr / scored

    return {
        "rec_id": rec_id,
        "der_percent": der_pct,
        "scored_time": scored,
        "E_ms": e_ms,
        "E_fa": e_fa,
        "E_cf": e_cf,
    }


def main():
    hyp_files = sorted(HYP_RTTM_DIR.glob(f"*{HYP_SUFFIX}.rttm"))

    if not hyp_files:
        print(f"No hypothesis RTTMs found in {HYP_RTTM_DIR}")
        return

    rows = []
    for hyp_path in hyp_files:
        rec_id = hyp_path.stem.replace(HYP_SUFFIX, "")
        ref_path = REF_RTTM_DIR / f"{rec_id}{REF_SUFFIX}.rttm"

        if not ref_path.exists():
            print(f"Skipped {rec_id}: reference RTTM not found at {ref_path}")
            continue

        result = score_recording(rec_id, ref_path, hyp_path)
        if result:
            rows.append(result)
            print(f"{rec_id}: DER={result['der_percent']:.2f}%  "
                  f"E_ms={result['E_ms']:.4f}  E_fa={result['E_fa']:.4f}  E_cf={result['E_cf']:.4f}")

    if not rows:
        print("No recordings scored successfully.")
        return

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["rec_id", "der_percent", "scored_time", "E_ms", "E_fa", "E_cf"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nScored {len(rows)} recordings. Results written to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
