"""F-ratio S_B / S_W (column J_trace) from ECAPA embeddings of short single-speaker windows.

Usage: python features/extract_A_fr_uemtrimmed.py [dev|eval|displace_m]
Recordings already in the output file are skipped.
"""
import os
import sys
import csv
import math
from collections import defaultdict

import numpy as np

# --------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------
ROOT = "/mnt/raid0/data1/nikhil/projects/causal_analysis"
RTTM_FILES = {
    "dev": f"{ROOT}/uem_trimmed/dev_ref_trimmed.rttm",
    "eval": f"{ROOT}/uem_trimmed/eval_ref_trimmed.rttm",
}
AUDIO_DIRS = {
    "dev": f"{ROOT}/uem_trimmed/dev/flac",
    "eval": f"{ROOT}/uem_trimmed/eval/flac",
}
OUTPUT_CSV = f"{ROOT}/dihard3_A_fr_uemtrimmed.csv"

# DISPLACE-M (Track 1 SD, Hindi dev): one RTTM per recording, full audio
DISPLACE_M_DIR = ("/mnt/raid0/data1/nikhil/datasets/diarization_adult/"
                  "DISPLACE-M_2026/Track_1_SD_DevData_1/Hindi/data")
DISPLACE_M_RTTM_DIR = f"{DISPLACE_M_DIR}/rttm"     # <id>_SPEAKER.rttm
DISPLACE_M_WAV_DIR = f"{DISPLACE_M_DIR}/wav"       # <id>.wav
DISPLACE_M_OUTPUT_CSV = f"{ROOT}/displace_m_A_fr.csv"

ECAPA_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
ECAPA_SAVEDIR = f"{ROOT}/pretrained_models/spkrec-ecapa-voxceleb"
TARGET_SR = 16000

WIN_S = 1.5      # window length (s)
HOP_S = 0.75     # window hop (s)
MAX_WIN = 200    # max windows per speaker
MIN_WIN = 2      # min windows for a speaker to count
BATCH = 64       # windows per ECAPA forward pass

FIELDNAMES = ["uri", "split", "k_speakers", "k_valid", "n_windows",
              "A_fr", "A_fr_log", "J_trace"]


# 1. Pure functions (no audio, no model)
def parse_rttm(path):
    """Read an RTTM file: recording -> speaker turns."""
    segs = defaultdict(lambda: defaultdict(list))
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) < 8 or p[0] != "SPEAKER":
                continue
            start, dur = float(p[3]), float(p[4])
            segs[p[1]][p[7]].append((start, start + dur))
    return segs


def merge_intervals(iv):
    """Union of intervals, sorted and non-overlapping."""
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def subtract_intervals(a, b):
    """Parts of intervals a not covered by intervals b (both merged)."""
    out = []
    for s, e in a:
        cur = s
        for bs, be in b:
            if be <= cur or bs >= e:
                continue
            if bs > cur:
                out.append((cur, bs))
            cur = max(cur, be)
            if cur >= e:
                break
        if cur < e:
            out.append((cur, e))
    return out


def single_speaker_regions(speaker_dict):
    """speaker -> regions where ONLY that speaker talks."""
    merged = {spk: merge_intervals(iv) for spk, iv in speaker_dict.items()}
    out = {}
    for spk, iv in merged.items():
        others = merge_intervals(
            [x for o, ivo in merged.items() if o != spk for x in ivo])
        out[spk] = subtract_intervals(iv, others)
    return out


def window_starts(regions, win=WIN_S, hop=HOP_S, max_win=MAX_WIN):
    """Start times of the windows, at most max_win."""
    starts = []
    for s, e in regions:
        t = s
        while t + win <= e + 1e-9:
            starts.append(t)
            t += hop
    if len(starts) > max_win:
        idx = np.linspace(0, len(starts) - 1, max_win).round().astype(int)
        starts = [starts[i] for i in idx]
    return starts


def fisher_ratio(emb_by_speaker):
    """F-ratio of the L2-normalized embeddings: (ANOVA F, S_B / S_W)."""
    groups = [np.asarray(x, float) for x in emb_by_speaker.values()
              if len(x) >= MIN_WIN]
    K = len(groups)
    N = sum(len(g) for g in groups)
    if K < 2 or N <= K:
        return float("nan"), float("nan")
    mu = np.vstack(groups).mean(axis=0)
    s_b = sum(len(g) * np.sum((g.mean(axis=0) - mu) ** 2) for g in groups)
    s_w = sum(np.sum((g - g.mean(axis=0)) ** 2) for g in groups)
    if s_w <= 0:
        return float("nan"), float("nan")
    F = (s_b / (K - 1)) / (s_w / (N - K))
    J = s_b / s_w
    return float(F), float(J)


def displace_m_recordings(rttm_dir):
    """(uri, speakers) for every RTTM in a folder."""
    out = []
    for name in sorted(os.listdir(rttm_dir)):
        if not name.endswith(".rttm"):
            continue
        uri = name[:-len(".rttm")]
        if uri.endswith("_SPEAKER"):
            uri = uri[:-len("_SPEAKER")]
        spk = defaultdict(list)
        for d in parse_rttm(os.path.join(rttm_dir, name)).values():
            for k, iv in d.items():
                spk[k].extend(iv)
        out.append((uri, spk))
    return out


# --------------------------------------------------------------------
# 2. Audio + model
# --------------------------------------------------------------------
def main():
    import torch
    import torchaudio
    try:
        from speechbrain.inference.speaker import EncoderClassifier
    except ModuleNotFoundError:
        from speechbrain.pretrained import EncoderClassifier

    splits = sys.argv[1:] or ["dev", "eval"]
    if "displace_m" in splits:
        if len(splits) > 1:
            sys.exit("Run displace_m on its own: ... extract_A_fr_uemtrimmed.py displace_m")
        out_csv = DISPLACE_M_OUTPUT_CSV
        jobs = [("displace_m", uri, spk, f"{DISPLACE_M_WAV_DIR}/{uri}.wav")
                for uri, spk in displace_m_recordings(DISPLACE_M_RTTM_DIR)]
    else:
        out_csv = OUTPUT_CSV
        jobs = [(split, uri, spk, f"{AUDIO_DIRS[split]}/{uri}.flac")
                for split in splits
                for uri, spk in sorted(parse_rttm(RTTM_FILES[split]).items())]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clf = EncoderClassifier.from_hparams(
        source=ECAPA_SOURCE, savedir=ECAPA_SAVEDIR,
        run_opts={"device": device})
    print(f"ECAPA loaded on {device}.")

    done = set()
    if os.path.isfile(out_csv):
        with open(out_csv) as f:
            done = {r["uri"] for r in csv.DictReader(f)}
        print(f"[RESUME] {len(done)} recordings already done.")
    new = not os.path.isfile(out_csv)
    fh = open(out_csv, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=FIELDNAMES)
    if new:
        w.writeheader()

    def embed(wav, starts):
        n = int(round(WIN_S * TARGET_SR))
        chunks = [wav[int(round(t * TARGET_SR)):int(round(t * TARGET_SR)) + n]
                  for t in starts]
        chunks = [c for c in chunks if c.shape[0] == n]
        out = []
        for i in range(0, len(chunks), BATCH):
            batch = torch.stack(chunks[i:i + BATCH]).to(device)
            with torch.no_grad():
                e = clf.encode_batch(batch).squeeze(1)       # [B, 192]
            e = torch.nn.functional.normalize(e, dim=1)
            out.append(e.cpu().numpy())
        return np.vstack(out) if out else np.zeros((0, 192))

    for split, uri, spk_dict, audio_path in jobs:
        if uri in done:
            continue
        row = {"uri": uri, "split": split, "k_speakers": len(spk_dict),
               "k_valid": 0, "n_windows": 0, "A_fr": "", "A_fr_log": "",
               "J_trace": ""}
        if len(spk_dict) >= 2:
            wav, sr = torchaudio.load(audio_path)
            wav = wav.mean(dim=0)
            if sr != TARGET_SR:
                wav = torchaudio.functional.resample(wav, sr, TARGET_SR)
            regions = single_speaker_regions(spk_dict)
            embs = {spk: embed(wav, window_starts(r))
                    for spk, r in regions.items()}
            F, J = fisher_ratio(embs)
            valid = [e for e in embs.values() if len(e) >= MIN_WIN]
            row.update(k_valid=len(valid),
                       n_windows=sum(len(e) for e in valid))
            if not math.isnan(F):
                row.update(A_fr=round(F, 6), A_fr_log=round(math.log(F), 6),
                           J_trace=round(J, 6))
        w.writerow(row)
        fh.flush()
        print(f"[{split}] {uri}: K={row['k_speakers']} "
              f"valid={row['k_valid']} N={row['n_windows']} "
              f"A_fr={row['A_fr']}")
    fh.close()
    print(f"Done: {out_csv}")


if __name__ == "__main__":
    main()
