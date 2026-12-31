"""Keep only the UEM-scored regions of the DIHARD-III audio and reference RTTMs."""
import os
import glob
import numpy as np

# --------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------
UEM_DEV = "/mnt/raid0/data1/nikhil/datasets/diarization_adult/DIHARD-III/third_dihard_challenge_dev_LDC2022S12/third_dihard_challenge_dev/data/uem_scoring/full/all.uem"
UEM_EVAL = "/mnt/raid0/data1/nikhil/datasets/diarization_adult/DIHARD-III/third_dihard_challenge_eval_LDC2022S14/third_dihard_challenge_eval/data/uem_scoring/full/all.uem"

FLAC_DIR_DEV = "/mnt/raid0/data1/nikhil/datasets/diarization_adult/DIHARD-III/third_dihard_challenge_dev_LDC2022S12/third_dihard_challenge_dev/data/flac"
FLAC_DIR_EVAL = "/mnt/raid0/data1/nikhil/datasets/diarization_adult/DIHARD-III/third_dihard_challenge_eval_LDC2022S14/third_dihard_challenge_eval/data/flac"

REF_RTTM_DEV = "/mnt/raid0/data1/nikhil/projects/DiariZen/ref_rttms/fullref_dihard_dev.rttm"
REF_RTTM_EVAL = "/mnt/raid0/data1/nikhil/projects/DiariZen/ref_rttms/fullref_dihard_eval.rttm"

OUT_FLAC_DIR_DEV = "/mnt/raid0/data1/nikhil/projects/causal_analysis/uem_trimmed/dev/flac"
OUT_FLAC_DIR_EVAL = "/mnt/raid0/data1/nikhil/projects/causal_analysis/uem_trimmed/eval/flac"
OUT_RTTM_DEV = "/mnt/raid0/data1/nikhil/projects/causal_analysis/uem_trimmed/dev_ref_trimmed.rttm"
OUT_RTTM_EVAL = "/mnt/raid0/data1/nikhil/projects/causal_analysis/uem_trimmed/eval_ref_trimmed.rttm"


# --------------------------------------------------------------------
# UEM parsing
# --------------------------------------------------------------------
def parse_uem(path):
    """file_id -> list of (start, end)."""
    intervals = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 4:
                continue
            file_id = parts[0]
            start, end = float(parts[2]), float(parts[3])
            intervals.setdefault(file_id, []).append((start, end))
    for file_id in intervals:
        intervals[file_id].sort(key=lambda iv: iv[0])
    return intervals


# --------------------------------------------------------------------
# RTTM parsing
# --------------------------------------------------------------------
def parse_rttm(path):
    """Read an RTTM file: recording -> speaker turns."""
    turns = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 8 or parts[0] != "SPEAKER":
                continue
            file_id = parts[1]
            onset = float(parts[3])
            dur = float(parts[4])
            speaker = parts[7]
            turns.setdefault(file_id, []).append((onset, dur, speaker))
    return turns


# --------------------------------------------------------------------
# Time mapping
# --------------------------------------------------------------------
def build_sample_mapping(intervals_sec, sr):
    """Map each UEM interval from original to trimmed time."""
    mapping = []
    cursor = 0
    for start, end in intervals_sec:
        os_samp = int(round(start * sr))
        oe_samp = int(round(end * sr))
        if oe_samp <= os_samp:
            continue
        mapping.append((os_samp, oe_samp, cursor))
        cursor += (oe_samp - os_samp)
    return mapping


def remap_and_clip_turns(turns, mapping, sr):
    """Clip the speaker turns to the UEM and move them to trimmed time."""
    new_turns = []
    for onset, dur, speaker in turns:
        t_start_samp = int(round(onset * sr))
        t_end_samp = int(round((onset + dur) * sr))
        for os_samp, oe_samp, new_start_samp in mapping:
            ov_start = max(t_start_samp, os_samp)
            ov_end = min(t_end_samp, oe_samp)
            if ov_end > ov_start:
                new_onset_samp = new_start_samp + (ov_start - os_samp)
                new_dur_samp = ov_end - ov_start
                new_turns.append((
                    new_onset_samp / sr,
                    new_dur_samp / sr,
                    speaker,
                ))
    return new_turns


# --------------------------------------------------------------------
# Audio extraction and concatenation
# --------------------------------------------------------------------
def trim_and_concatenate_audio(flac_path, mapping, out_path):
    """Write the UEM regions as one FLAC file."""
    import soundfile as sf

    try:
        audio, sr = sf.read(flac_path, dtype="float64")
    except Exception as e:
        print(f"  [ERROR] Could not read {flac_path}: {e}")
        return None

    n_samples_total = audio.shape[0]
    segments = []
    for os_samp, oe_samp, _ in mapping:
        if oe_samp > n_samples_total:
            print(f"  [WARN] UEM interval end ({oe_samp} samples) exceeds "
                  f"audio length ({n_samples_total} samples) for "
                  f"{os.path.basename(flac_path)} — clipping to file end.")
            oe_samp = n_samples_total
        if oe_samp <= os_samp:
            continue
        segments.append(audio[os_samp:oe_samp])

    if not segments:
        print(f"  [WARN] No valid UEM segments for {flac_path} — skipping.")
        return None

    trimmed = np.concatenate(segments, axis=0)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sf.write(out_path, trimmed, sr, format="FLAC")
    return sr


# --------------------------------------------------------------------
# Write remapped RTTM
# --------------------------------------------------------------------
def write_rttm(out_path, file_id_to_turns):
    """Write the segments in RTTM format."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        for file_id, turns in file_id_to_turns.items():
            for onset, dur, speaker in sorted(turns, key=lambda t: t[0]):
                f.write(f"SPEAKER {file_id} 1 {onset:.3f} {dur:.3f} "
                        f"<NA> <NA> {speaker} <NA> <NA>\n")


# --------------------------------------------------------------------
# Main
# --------------------------------------------------------------------
def process_split(uem_path, flac_dir, ref_rttm_path, out_flac_dir, out_rttm_path,
                   split_name):
    """Trim all recordings of one split."""
    print(f"\n{'='*78}\nProcessing {split_name} split\n{'='*78}")

    uem = parse_uem(uem_path)
    ref_turns = parse_rttm(ref_rttm_path)
    print(f"  UEM entries: {len(uem)} recordings")
    print(f"  Reference RTTM: {len(ref_turns)} recordings")

    flac_files = {os.path.splitext(os.path.basename(f))[0]: f
                  for f in glob.glob(os.path.join(flac_dir, "*.flac"))}
    print(f"  FLAC files found: {len(flac_files)}")

    output_turns = {}
    n_processed = 0
    n_missing_audio = 0
    n_missing_ref = 0

    sorted_ids = sorted(uem.keys())
    for i, file_id in enumerate(sorted_ids, 1):
        if i % 25 == 0 or i == 1 or i == len(sorted_ids):
            print(f"  ... progress: {i}/{len(sorted_ids)} recordings")

        if file_id not in flac_files:
            n_missing_audio += 1
            print(f"  [WARN] No FLAC file found for {file_id} — skipping.")
            continue

        mapping_sec = uem[file_id]
        out_path = os.path.join(out_flac_dir, f"{file_id}.flac")

        import soundfile as sf
        try:
            info = sf.info(flac_files[file_id])
            sr = info.samplerate
        except Exception as e:
            print(f"  [ERROR] Could not read header for {file_id}: {e}")
            continue

        mapping = build_sample_mapping(mapping_sec, sr)
        actual_sr = trim_and_concatenate_audio(flac_files[file_id], mapping, out_path)
        if actual_sr is None:
            continue

        if file_id not in ref_turns:
            n_missing_ref += 1
            print(f"  [WARN] No reference RTTM turns for {file_id} — "
                  f"audio trimmed but no reference to remap.")
            output_turns[file_id] = []
        else:
            output_turns[file_id] = remap_and_clip_turns(
                ref_turns[file_id], mapping, actual_sr)

        n_processed += 1

    write_rttm(out_rttm_path, output_turns)

    print(f"\n  Processed: {n_processed}/{len(uem)} recordings")
    print(f"  Missing audio: {n_missing_audio}")
    print(f"  Missing reference: {n_missing_ref}")
    print(f"  Trimmed audio written to: {out_flac_dir}")
    print(f"  Remapped reference RTTM written to: {out_rttm_path}")


def main():
    process_split(UEM_DEV, FLAC_DIR_DEV, REF_RTTM_DEV,
                   OUT_FLAC_DIR_DEV, OUT_RTTM_DEV, "dev")
    process_split(UEM_EVAL, FLAC_DIR_EVAL, REF_RTTM_EVAL,
                   OUT_FLAC_DIR_EVAL, OUT_RTTM_EVAL, "eval")


if __name__ == "__main__":
    main()
