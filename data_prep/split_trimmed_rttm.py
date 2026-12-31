"""Split the combined trimmed RTTM into one file per recording."""
import os
from collections import defaultdict

COMBINED_RTTM = {
    "dev": "/mnt/raid0/data1/nikhil/projects/causal_analysis/uem_trimmed/dev_ref_trimmed.rttm",
    "eval": "/mnt/raid0/data1/nikhil/projects/causal_analysis/uem_trimmed/eval_ref_trimmed.rttm",
}

# Mirrored DIHARD-layout output, per split
OUT_RTTM_DIR = {
    "dev": "/mnt/raid0/data1/nikhil/projects/causal_analysis/uem_trimmed_mirror/dev/data/rttm",
    "eval": "/mnt/raid0/data1/nikhil/projects/causal_analysis/uem_trimmed_mirror/eval/data/rttm",
}


def split_combined_rttm(combined_path, out_dir):
    """Write one RTTM per recording."""
    os.makedirs(out_dir, exist_ok=True)
    by_uri = defaultdict(list)
    with open(combined_path) as f:
        for line in f:
            parts = line.split()
            if not parts or parts[0] != "SPEAKER":
                continue
            uri = parts[1]
            by_uri[uri].append(line if line.endswith("\n") else line + "\n")

    for uri, lines in by_uri.items():
        out_path = os.path.join(out_dir, f"{uri}.rttm")
        with open(out_path, "w") as f:
            f.writelines(lines)

    return len(by_uri)


def main():
    for split, combined_path in COMBINED_RTTM.items():
        n = split_combined_rttm(combined_path, OUT_RTTM_DIR[split])
        print(f"{split}: split into {n} per-recording RTTM files -> {OUT_RTTM_DIR[split]}")


if __name__ == "__main__":
    main()
