"""Pyannote VAD for DIHARD-III.

Usage: python vad/pyannote_vad.py [dev|eval]
"""
import gc
import os
import sys
from pathlib import Path

import torch
from tqdm import tqdm
from pyannote.audio import Model
from pyannote.audio.pipelines import VoiceActivityDetection

ARGS = sys.argv[1:]
SPLIT = ARGS.pop(0) if ARGS and ARGS[0] in ("dev", "eval") else "dev"
LIMIT = int(ARGS[0]) if ARGS else None
print("SPLIT =", SPLIT)

INPUT_ROOT = Path(f"/mnt/raid0/data1/nikhil/projects/causal_analysis/uem_trimmed/{SPLIT}/flac")
OUTPUT_ROOT = Path(f"/mnt/raid0/data1/nikhil/projects/causal_analysis/pyannote_vad_dihard3_uem_trimmed_{SPLIT}")
HF_TOKEN = os.environ["HF_TOKEN"]

# Same settings as for DISPLACE-M
HYPER_PARAMETERS = {"min_duration_on": 0.20, "min_duration_off": 0.30}

# Load the VAD
model = Model.from_pretrained("pyannote/segmentation-3.0", token=HF_TOKEN)
pipeline = VoiceActivityDetection(segmentation=model)
pipeline.instantiate(HYPER_PARAMETERS)
if torch.cuda.is_available():
    pipeline.to(torch.device("cuda"))

# Process
audio_files = sorted(INPUT_ROOT.rglob("*.flac"))
if LIMIT:
    audio_files = audio_files[:LIMIT]
print(f"Found {len(audio_files)} files")

done = 0
for audio_path in tqdm(audio_files, desc="Pyannote VAD"):
    out = OUTPUT_ROOT / audio_path.relative_to(INPUT_ROOT).with_suffix(".txt")
    if out.exists() and out.stat().st_size > 0:      # already done: skip
        done += 1
        continue
    vad = None                                        # so `del vad` works if the pipeline fails
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        vad = pipeline(str(audio_path))
        tmp = out.with_suffix(".tmp")                 # write to a temp file, then rename,
        with open(tmp, "w") as f:                     # so a kill never leaves a half-written file
            for seg in vad.get_timeline().support():
                f.write(f"{seg.start:.3f} {seg.end:.3f}\n")
        tmp.rename(out)
        done += 1
    except Exception as e:
        print(f"\nSkipped {audio_path.name}: {e}")
    del vad
    gc.collect()
    torch.cuda.empty_cache()
