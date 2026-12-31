"""Speaker similarity (A_sim): mean pairwise cosine similarity of the ECAPA speaker embeddings.

Recordings already in the output file are skipped.
"""
import os
import csv
from collections import defaultdict

import torch
import torchaudio

try:
    from speechbrain.inference.speaker import EncoderClassifier
except ModuleNotFoundError:
    from speechbrain.pretrained import EncoderClassifier

# --------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------
RTTM_FILES = {
    "dev": "/mnt/raid0/data1/nikhil/projects/causal_analysis/uem_trimmed/dev_ref_trimmed.rttm",
    "eval": "/mnt/raid0/data1/nikhil/projects/causal_analysis/uem_trimmed/eval_ref_trimmed.rttm",
}

AUDIO_DIRS = {
    "dev": "/mnt/raid0/data1/nikhil/projects/causal_analysis/uem_trimmed/dev/flac",
    "eval": "/mnt/raid0/data1/nikhil/projects/causal_analysis/uem_trimmed/eval/flac",
}

OUTPUT_CSV = "/mnt/raid0/data1/nikhil/projects/causal_analysis/dihard3_A_sim_uemtrimmed.csv"

ECAPA_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
ECAPA_SAVEDIR = "/mnt/raid0/data1/nikhil/projects/causal_analysis/pretrained_models/spkrec-ecapa-voxceleb"

TARGET_SR = 16000


# --------------------------------------------------------------------
# 1. Parse RTTMs
# --------------------------------------------------------------------
def parse_rttm(path, split):
    """Read an RTTM file: recording -> speaker turns."""
    segments = defaultdict(lambda: defaultdict(list))
    n_lines = 0
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or not line.startswith("SPEAKER"):
                continue
            fields = line.split()
            if len(fields) < 8:
                print(f"[WARN] Skipping malformed line in {path}: {line}")
                continue
            uri = fields[1]
            start = float(fields[3])
            dur = float(fields[4])
            speaker_id = fields[7]
            segments[uri][speaker_id].append((start, dur))
            n_lines += 1
            if n_lines == 1:
                print(f"[{split}] Sample parsed line -> uri={uri}, "
                      f"speaker={speaker_id}, start={start}, dur={dur}")
    print(f"[{split}] Parsed {n_lines} segment lines across "
          f"{len(segments)} recordings.")
    return segments


# --------------------------------------------------------------------
# 2. Audio loading + per-speaker concatenation
# --------------------------------------------------------------------
def find_audio_path(uri, split):
    """Path of the audio file of a recording."""
    base = AUDIO_DIRS[split]
    candidates = [
        os.path.join(base, f"{uri}.flac"),
        os.path.join(base, f"{uri}.FLAC"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


def load_speaker_waveform(audio_path, speaker_segments, target_sr=TARGET_SR):
    """All speech of one speaker as one waveform."""
    wav, sr = torchaudio.load(audio_path)  # [channels, samples]
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)  # mono-mix if needed
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
        sr = target_sr

    chunks = []
    total_dur = 0.0
    for start, dur in speaker_segments:
        s_idx = int(round(start * sr))
        e_idx = int(round((start + dur) * sr))
        e_idx = min(e_idx, wav.shape[1])
        if e_idx > s_idx:
            chunks.append(wav[:, s_idx:e_idx])
            total_dur += dur

    if not chunks:
        return None, 0.0

    concatenated = torch.cat(chunks, dim=1)  # [1, samples]
    return concatenated, total_dur


# --------------------------------------------------------------------
# 3. Main extraction loop
# --------------------------------------------------------------------
FIELDNAMES = ["uri", "split", "k_speakers", "total_pairs", "A_sim"]


def load_already_done(path):
    """Recordings already in the output file."""
    if not os.path.isfile(path):
        return set()
    done = set()
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            done.add(row["uri"])
    return done


def main():
    already_done = load_already_done(OUTPUT_CSV)
    if already_done:
        print(f"[RESUME] Found existing {OUTPUT_CSV} with "
              f"{len(already_done)} recordings already processed — "
              f"these will be skipped.")

    print("Loading ECAPA-TDNN encoder...")
    classifier = EncoderClassifier.from_hparams(
        source=ECAPA_SOURCE,
        savedir=ECAPA_SAVEDIR,
        run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"},
    )
    print(f"Model loaded on "
          f"{'cuda' if torch.cuda.is_available() else 'cpu'}.")

    file_exists = os.path.isfile(OUTPUT_CSV)
    csv_file = open(OUTPUT_CSV, "a" if file_exists else "w", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=FIELDNAMES)
    if not file_exists:
        writer.writeheader()
        csv_file.flush()

    def write_row(row):
        writer.writerow(row)
        csv_file.flush()
        os.fsync(csv_file.fileno())  # force to disk, not just OS buffer

    n_written_this_run = 0
    short_speaker_flags = []  # (uri, speaker_id, total_dur) for < 3s

    for split in ("dev", "eval"):
        rttm_path = RTTM_FILES[split]
        if not os.path.isfile(rttm_path):
            print(f"[ERROR] RTTM not found: {rttm_path}")
            continue

        segments_by_uri = parse_rttm(rttm_path, split)

        for uri, speaker_dict in sorted(segments_by_uri.items()):
            if uri in already_done:
                continue

            audio_path = find_audio_path(uri, split)
            if audio_path is None:
                print(f"[WARN] No audio found for uri={uri} ({split}); "
                      f"skipping.")
                continue

            speaker_ids = sorted(speaker_dict.keys())
            k = len(speaker_ids)

            if k == 1:
                write_row({
                    "uri": uri, "split": split, "k_speakers": k,
                    "total_pairs": 0, "A_sim": "",
                })
                n_written_this_run += 1
                continue

            # Embed each speaker
            embeddings = {}
            for spk in speaker_ids:
                wav_concat, total_dur = load_speaker_waveform(
                    audio_path, speaker_dict[spk]
                )
                if wav_concat is None:
                    print(f"[WARN] Empty waveform for {uri}/{spk}; "
                          f"excluding from pairwise similarity.")
                    continue
                if total_dur < 3.0:
                    short_speaker_flags.append((uri, spk, round(total_dur, 2)))

                with torch.no_grad():
                    emb = classifier.encode_batch(wav_concat)  # [1,1,192]
                embeddings[spk] = emb.squeeze().cpu()

            valid_speakers = list(embeddings.keys())
            k_valid = len(valid_speakers)

            if k_valid < 2:
                write_row({
                    "uri": uri, "split": split, "k_speakers": k,
                    "total_pairs": 0, "A_sim": "",
                })
                n_written_this_run += 1
                continue

            # Pairwise cosine similarity
            sims = []
            for i in range(k_valid):
                for j in range(i + 1, k_valid):
                    v1 = embeddings[valid_speakers[i]]
                    v2 = embeddings[valid_speakers[j]]
                    cos = torch.nn.functional.cosine_similarity(
                        v1.unsqueeze(0), v2.unsqueeze(0)
                    ).item()
                    sims.append(cos)

            a_sim = sum(sims) / len(sims)
            write_row({
                "uri": uri, "split": split, "k_speakers": k,
                "total_pairs": len(sims), "A_sim": round(a_sim, 6),
            })
            n_written_this_run += 1
            print(f"[{split}] {uri}: k={k} A_sim={a_sim:.4f} "
                  f"({len(sims)} pairs)")

    csv_file.close()

    print(f"\nWrote {n_written_this_run} new rows this run "
          f"({len(already_done)} skipped as already done) to {OUTPUT_CSV}")

    if short_speaker_flags:
        print(f"\n[DIAGNOSTIC] {len(short_speaker_flags)} speakers with "
              f"< 3s total reference speech (kept, not dropped):")
        for uri, spk, dur in short_speaker_flags[:20]:
            print(f"  {uri} / speaker {spk}: {dur}s")
        if len(short_speaker_flags) > 20:
            print(f"  ... and {len(short_speaker_flags) - 20} more.")


if __name__ == "__main__":
    main()
