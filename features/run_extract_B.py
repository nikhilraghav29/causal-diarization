"""Run extract_A_fr_uemtrimmed.py with your own folders.

Usage:
  python features/run_extract_B.py displace_m RTTM_DIR WAV_DIR OUT.csv
  python features/run_extract_B.py dihard3 DEV_RTTM_DIR DEV_FLAC_DIR EVAL_RTTM_DIR EVAL_FLAC_DIR OUT.csv
"""
import glob
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract_A_fr_uemtrimmed as ex

ex.ECAPA_SAVEDIR = os.path.abspath("work/ecapa")
what, args = sys.argv[1], sys.argv[2:]
if what == "displace_m":
    ex.DISPLACE_M_RTTM_DIR, ex.DISPLACE_M_WAV_DIR, ex.DISPLACE_M_OUTPUT_CSV = args
    sys.argv = ["x", "displace_m"]
else:
    dev_ref, ex.AUDIO_DIRS["dev"], eval_ref, ex.AUDIO_DIRS["eval"], ex.OUTPUT_CSV = args
    tmp = tempfile.mkdtemp()
    for split, folder in (("dev", dev_ref), ("eval", eval_ref)):   # the script reads one file per split
        ex.RTTM_FILES[split] = f"{tmp}/{split}.rttm"
        with open(ex.RTTM_FILES[split], "w") as out:
            for p in sorted(glob.glob(f"{folder}/*.rttm")):
                out.write(open(p).read().rstrip("\n") + "\n")
    sys.argv = ["x", "dev", "eval"]
ex.main()
