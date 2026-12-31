"""Check that the VAD settings reproduce the earlier DISPLACE-M output."""
import os
from pathlib import Path
from pyannote.audio import Model
from pyannote.audio.pipelines import VoiceActivityDetection

WAV_DIR = Path("/mnt/raid0/data1/nikhil/projects/DISPLACE-M/DISPLACE-2026-Baselines/Track1_SD/data_directory/data_dev1/wav")
OLD_VAD = Path("/mnt/raid0/data1/nikhil/projects/multi_kernel_learning/pyannote_vad_displace_dev_phase_1")
N_FILES = 3

# Load the same model and the same two settings planned for DIHARD-III
model = Model.from_pretrained("pyannote/segmentation-3.0", token=os.environ["HF_TOKEN"])
pipeline = VoiceActivityDetection(segmentation=model)
pipeline.instantiate({"min_duration_on": 0.10, "min_duration_off": 0.0})

def read_txt(path):
    """Read "start end" lines."""
    segs = []
    for line in path.read_text().splitlines():
        if line.strip():
            s, e = line.split()[:2]
            segs.append((float(s), float(e)))
    return segs

CANDIDATES = [
    {"min_duration_on": 0.10, "min_duration_off": 0.0},
    {"min_duration_on": 0.20, "min_duration_off": 0.30},
    {"min_duration_on": 0.10, "min_duration_off": 0.30},
    {"min_duration_on": 0.20, "min_duration_off": 0.0},
]

for wav in sorted(WAV_DIR.glob("*.wav"))[:N_FILES]:
    old = read_txt(next(OLD_VAD.rglob(wav.stem + ".txt")))
    print(f"{wav.stem}: OLD = {sum(e-s for s,e in old):7.1f} s, {len(old):4d} segments")
    for params in CANDIDATES:
        pipeline.instantiate(params)
        new = [(s.start, s.end) for s in pipeline(str(wav)).get_timeline().support()]
        print(f"    {params} -> {sum(e-s for s,e in new):7.1f} s, {len(new):4d} segments")
