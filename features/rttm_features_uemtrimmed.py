"""Overlap ratio, speaker count and turn rate from the trimmed reference RTTMs."""
import os
from collections import defaultdict
import pandas as pd

RTTM_FILES = {
    "dev": "/mnt/raid0/data1/nikhil/projects/causal_analysis/uem_trimmed/dev_ref_trimmed.rttm",
    "eval": "/mnt/raid0/data1/nikhil/projects/causal_analysis/uem_trimmed/eval_ref_trimmed.rttm",
}

METADATA_DIR = "/mnt/raid0/data1/nikhil/projects/causal_analysis/dihard3/metadata"
os.makedirs(METADATA_DIR, exist_ok=True)


def parse_combined_rttm(path):
    """uri -> list of (speaker, onset, offset)."""
    by_uri = defaultdict(list)
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if not parts or parts[0] != "SPEAKER":
                continue
            uri = parts[1]
            onset = float(parts[3])
            dur = float(parts[4])
            speaker_id = parts[7]
            by_uri[uri].append((speaker_id, onset, onset + dur))
    for uri in by_uri:
        by_uri[uri].sort(key=lambda x: x[1])
    return by_uri


# --------------------------------------------------------------------

# --------------------------------------------------------------------
def compute_overlap_duration(segments):
    """Duration of overlapping speech."""
    if not segments:
        return 0.0
    events = []
    for _, onset, offset in segments:
        events.append((onset, 1))
        events.append((offset, -1))
    events.sort()

    overlap_dur = 0.0
    active = 0
    prev_t = events[0][0]
    for t, delta in events:
        if active >= 2:
            overlap_dur += t - prev_t
        active += delta
        prev_t = t
    return overlap_dur


def compute_speech_duration(segments):
    """Total duration of speech."""
    if not segments:
        return 0.0
    intervals = sorted([(onset, offset) for _, onset, offset in segments])
    merged = [intervals[0]]
    for onset, offset in intervals[1:]:
        last_onset, last_offset = merged[-1]
        if onset <= last_offset:
            merged[-1] = (last_onset, max(last_offset, offset))
        else:
            merged.append((onset, offset))
    return sum(offset - onset for onset, offset in merged)


def compute_turn_rate(segments):
    """Speaker turns per minute."""
    if len(segments) < 2:
        return 0.0
    n_turns = sum(
        1 for i in range(1, len(segments))
        if segments[i][0] != segments[i - 1][0]
    )
    speech_dur = compute_speech_duration(segments)
    if speech_dur <= 0:
        return 0.0
    return n_turns / (speech_dur / 60.0)


def extract_features(uri, segments):
    """Factors of one recording."""
    n_speakers = len(set(s[0] for s in segments))
    speech_dur = compute_speech_duration(segments)
    overlap_dur = compute_overlap_duration(segments)
    overlap_ratio = overlap_dur / speech_dur if speech_dur > 0 else 0.0
    turn_rate = compute_turn_rate(segments)

    return {
        "uri": uri,
        "A_spk_rttm": n_speakers,
        "speech_duration_rttm": speech_dur,
        "overlap_duration_rttm": overlap_dur,
        "A_ovl_rttm": overlap_ratio,
        "A_trn": turn_rate,
        "n_segments": len(segments),
        "n_turns": sum(
            1 for i in range(1, len(segments))
            if segments[i][0] != segments[i - 1][0]
        ) if len(segments) >= 2 else 0,
    }


def main():
    rows = []
    for split_name, rttm_path in RTTM_FILES.items():
        by_uri = parse_combined_rttm(rttm_path)
        print(f"{split_name}: {len(by_uri)} recordings found in {rttm_path}")
        for uri, segments in sorted(by_uri.items()):
            feats = extract_features(uri, segments)
            feats["split"] = split_name
            rows.append(feats)

    rttm_df = pd.DataFrame(rows)
    print(f"\nTotal recordings processed: {len(rttm_df)}")
    print(rttm_df[["A_spk_rttm", "A_ovl_rttm", "A_trn"]].describe())

    combined_path = f"{METADATA_DIR}/all_domains_recordings.csv"
    if os.path.exists(combined_path):
        meta = pd.read_csv(combined_path)
        merged = meta.merge(rttm_df, on=["uri", "split"], how="left")

        merged["ovl_diff"] = (merged["overlap_ratio"] - merged["A_ovl_rttm"]).abs()
        merged["spk_diff"] = (merged["num_speakers"] - merged["A_spk_rttm"]).abs()

        print("\n=== vs ORIGINAL (untrimmed) overlap_ratio ===")
        print(merged["ovl_diff"].describe())
        print(f"Recordings with |diff| > 0.01: {(merged['ovl_diff'] > 0.01).sum()} / {len(merged)}")

        print("\n=== vs ORIGINAL (untrimmed) num_speakers ===")
        print(merged["spk_diff"].describe())
        print(f"Recordings with mismatch: {(merged['spk_diff'] > 0).sum()} / {len(merged)}")

        out_path = f"{METADATA_DIR}/all_domains_with_rttm_features_uemtrimmed.csv"
        merged.to_csv(out_path, index=False)
        print(f"\nSaved merged table: {out_path}")
    else:
        out_path = f"{METADATA_DIR}/rttm_features_uemtrimmed_only.csv"
        rttm_df.to_csv(out_path, index=False)
        print(f"\n[!] {combined_path} not found — saved RTTM-only features: {out_path}")


if __name__ == "__main__":
    main()
