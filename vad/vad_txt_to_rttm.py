"""Convert VAD output from text files to RTTM."""
from pathlib import Path

VAD_DIR = Path("/mnt/raid0/data1/nikhil/projects/causal_analysis/pyannote_vad_dihard3_uem_trimmed_dev")
RTTM_DIR = Path("/mnt/raid0/data1/nikhil/projects/causal_analysis/pyannote_vad_dihard3_uem_trimmed_dev_rttm")
RTTM_DIR.mkdir(exist_ok=True)

n = 0
for txt in sorted(VAD_DIR.glob("*.txt")):
    rec = txt.stem
    lines = []
    for row in txt.read_text().splitlines():
        if not row.strip():
            continue
        start, end = map(float, row.split()[:2])
        # RTTM: type, file id, channel, start, duration, <NA>, <NA>, label, <NA>, <NA>
        lines.append(f"SPEAKER {rec} 1 {start:.3f} {end - start:.3f} <NA> <NA> speech <NA> <NA>")
    (RTTM_DIR / f"{rec}.rttm").write_text("\n".join(lines) + "\n")
    n += 1
print(f"Wrote {n} RTTM files to {RTTM_DIR}")
