"""SNR and C50 per recording: median of the Brouhaha frame values over speech frames."""
import os
import numpy as np
import pandas as pd

BROUHAHA_OUT = "/mnt/raid0/data1/nikhil/projects/causal_analysis/dihard3/brouhaha_output_uemtrimmed"
METADATA_DIR = "/mnt/raid0/data1/nikhil/projects/causal_analysis/dihard3/metadata"

FRAME_RATE = 59.26


def parse_vad_rttm(rttm_path):
    """Read the speech segments of one RTTM."""
    segments = []
    if not os.path.exists(rttm_path):
        return segments
    with open(rttm_path) as f:
        for line in f:
            parts = line.strip().split()
            if not parts or parts[0] != "SPEAKER":
                continue
            onset = float(parts[3]); dur = float(parts[4])
            segments.append((onset, onset + dur))
    return segments


def speech_mask(n_frames, segments, frame_rate):
    """Mark the frames that lie in speech."""
    mask = np.zeros(n_frames, dtype=bool)
    for onset, offset in segments:
        start = int(np.floor(onset * frame_rate))
        end = int(np.ceil(offset * frame_rate))
        mask[start:min(end, n_frames)] = True
    return mask


def aggregate_recording(uri, split_out_dir):
    """Median SNR and C50 of one recording."""
    snr_npy = os.path.join(split_out_dir, "detailed_snr_labels", f"{uri}.npy")
    c50_npy = os.path.join(split_out_dir, "c50", f"{uri}.npy")
    vad_rttm = os.path.join(split_out_dir, "rttm_files", f"{uri}.rttm")
    result = {"uri": uri}
    if not os.path.exists(snr_npy) or not os.path.exists(c50_npy):
        print(f"  [WARN] Missing npy for {uri}")
        result.update({"A_snr": np.nan, "A_rev": np.nan,
                        "A_snr_mean_all": np.nan, "A_rev_mean_all": np.nan,
                        "n_speech_frames": 0, "speech_ratio_vad": np.nan})
        return result
    snr_frames = np.load(snr_npy)
    c50_frames = np.load(c50_npy)
    n_frames = len(snr_frames)
    segments = parse_vad_rttm(vad_rttm)
    mask = speech_mask(n_frames, segments, FRAME_RATE)
    n_speech = int(mask.sum())
    if n_speech == 0:
        print(f"  [WARN] No speech frames for {uri} — falling back to all frames")
        mask = np.ones(n_frames, dtype=bool); n_speech = n_frames
    result["A_snr"] = float(np.median(snr_frames[mask]))
    result["A_rev"] = float(np.median(c50_frames[mask]))
    result["A_snr_mean_all"] = float(np.mean(snr_frames))
    result["A_rev_mean_all"] = float(np.mean(c50_frames))
    result["n_speech_frames"] = n_speech
    result["speech_ratio_vad"] = float(n_speech / n_frames)
    return result


def parse_txt_labels(txt_path):
    """Read label files."""
    values = {}
    if not os.path.exists(txt_path):
        return values
    with open(txt_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                values[parts[0]] = float(parts[1])
    return values


def main():
    rows = []
    for split in ["dev", "eval"]:
        split_out = os.path.join(BROUHAHA_OUT, split)
        if not os.path.exists(split_out):
            print(f"[WARN] Missing: {split_out}")
            continue
        snr_txt = parse_txt_labels(os.path.join(split_out, "mean_snr_labels.txt"))
        rev_txt = parse_txt_labels(os.path.join(split_out, "reverb_labels.txt"))
        snr_dir = os.path.join(split_out, "detailed_snr_labels")
        uris = sorted(f.replace(".npy", "") for f in os.listdir(snr_dir) if f.endswith(".npy"))
        print(f"\n{split}: {len(uris)} recordings")
        for uri in uris:
            rec = aggregate_recording(uri, split_out)
            rec["split"] = split
            rec["A_snr_brouhaha_txt"] = snr_txt.get(uri, np.nan)
            rec["A_rev_brouhaha_txt"] = rev_txt.get(uri, np.nan)
            rows.append(rec)
    df = pd.DataFrame(rows)
    print(f"\nTotal processed: {len(df)}")
    print(df[["A_snr", "A_rev", "A_snr_mean_all", "A_rev_mean_all", "speech_ratio_vad"]].describe())

    print("\n=== Cross-check: A_snr (speech median) vs Brouhaha txt mean ===")
    print((df["A_snr"] - df["A_snr_brouhaha_txt"]).abs().describe())
    print("\n=== Cross-check: A_rev (speech median) vs Brouhaha txt mean ===")
    print((df["A_rev"] - df["A_rev_brouhaha_txt"]).abs().describe())

    out_path = os.path.join(METADATA_DIR, "brouhaha_features_uemtrimmed.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved (standalone, not merged): {out_path}")


if __name__ == "__main__":
    main()
