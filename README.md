# Causal insights into speaker diarization

Code and data for the manuscript "Causal insights into speaker diarization".

Structural causal models estimate how recording factors (overlap, SNR, reverberation, speaker count, speaker separability) affect the three parts of the diarization error: missed speech, false alarm and speaker confusion. Two systems are analysed, a modular pipeline and DiariZen, on two corpora, DISPLACE-M and DIHARD-III.

## Repeat the results of the paper

No audio or GPU is needed. The tables in `data/` are enough.

```bash
conda env create -f envs/dowhy-env.yml
conda activate dowhy-env
bash run_all.sh
```

| Result in the paper | Script | Output in `results/` |
|---|---|---|
| DER table, DIHARD-III | `analysis/der_table.py` | `der_table_dihard3_dev.txt` |
| DISPLACE-M: graph test, adequacy, effects, confounding range | `causal/displace_m_pyannote_causal.py`, `causal/displace_m_diarizen_causal.py` | `displace_m_*.txt` |
| DIHARD-III: effects, compositional analysis, E-values | `causal/dihard3_pyannotevad_dev_causal.py`, `causal/dihard3_diarizen_dev_causal.py` | `dihard3_*_dev_*.csv` |
| DIHARD-III: violated graph tests | `causal/list_lmc_violations.py` | `dihard3_*_dev_graph_tests.txt` |
| Forest figure | `causal/forest_combined.py` | `forest_plots/forest_all.pdf` |

`run_all.sh` also repeats the analysis with speaker similarity instead of separability (`SEP_FACTOR=A_sim`, files ending in `_Asim`). In the file names, `pyannotevad` and `pyannote` mean the modular system.

## Recordings

| Corpus | Recordings | Left out |
|---|---|---|
| DISPLACE-M Dev | 77 | recording 3836246 |
| DIHARD-III Dev | 233 | 16 with one speaker; 5 in which fewer than two speakers have enough single-speaker speech |

## Factors and errors

| Name | Meaning |
|---|---|
| `D` | domain |
| `A_ovl` | overlap ratio |
| `A_snr`, `A_rev` | SNR and C50 in dB (Brouhaha, median over speech frames) |
| `A_spk` | number of speakers |
| `A_sep` | speaker separability, the balanced F-ratio |
| `A_sim` | speaker similarity, mean pairwise cosine similarity |
| `A_trn` | speaker turns per minute |
| `E_ms`, `E_fa`, `E_cf` | missed speech, false alarm, confusion, as fractions of the scored time |
| `Y` | `E_ms + E_fa + E_cf` |

Columns ending in `_raw` are not clipped. The DER tables use them.

**Balanced F-ratio.** With between-speaker scatter S_B, within-speaker scatter S_W, and p_k the share of the windows of speaker k:

    A_sep = (S_B / S_W) / (1 - sum_k p_k^2)

It uses ECAPA-TDNN embeddings of 1.5 s windows (0.75 s shift) of single-speaker speech, at most 200 windows per speaker. Speakers with fewer than two windows are left out.

## Data files

| File in `data/` | Contents |
|---|---|
| `dihard3/dihard3_pyannotevad_uemtrimmed_causal_matrix.csv` | factors and errors, modular system |
| `dihard3/dihard3_diarizen_uemtrimmed_causal_matrix.csv` | factors and errors, DiariZen |
| `dihard3/dihard3_oraclevad_uemtrimmed_causal_matrix.csv` | factors and errors, oracle VAD |
| `dihard3/dihard3_acoustic_factors_uemtrimmed.csv` | factors only |
| `dihard3/dihard3_F_bal.csv` | balanced F-ratio |
| `displace_m/displace_m_factors.csv` | factors, with the balanced F-ratio (`F_bal`) |
| `displace_m/displace_m_pyannote_scpna_der_scores.csv` | errors, modular system |
| `displace_m/displace_m_diarizen_der_scores.csv` | errors, DiariZen |

Audio, RTTMs and model files are not included. DIHARD-III and DISPLACE-M are available from their providers.

## From audio to the data files

These scripts need the audio. Set the paths at the top of each script first.

| Step | Folder | Main scripts |
|---|---|---|
| 1. Keep the scored regions of DIHARD-III | `data_prep/` | `uem_trim_audio_rttm.py`, `split_trimmed_rttm.py` |
| 2. Voice activity detection | `vad/` | `pyannote_vad.py`, `vad_txt_to_rttm.py` |
| 3. Modular system | `diarization/` | `diarize_dihard3_scpna.py`, `diarize_displace_m_scpna.py` |
| 4. DiariZen | `diarizen/` | `run_infer_*.sbatch` |
| 5. Scoring | `scoring/` | `score_*.py` |
| 6. Factors | `features/` | `rttm_features_uemtrimmed.py`, `run_brouhaha_uemtrimmed.sbatch`, `brouhaha_aggregate_uemtrimmed.py`, `extract_A_sim_uemtrimmed.py`, `merge_acoustic_factors_uemtrimmed.py` |
| 7. Balanced F-ratio | `features/` | `run_extract_B.py`, then `compute_balanced_fratio.py` |

Notes:

- `diarization/*.py`: `distribute_overlap` fails when a recording has a single segment. Failures are printed for each recording but not logged.
- The DISPLACE-M VAD output was produced earlier with the same Pyannote settings. The script in `vad/` is the DIHARD-III version.

## Systems

| System | VAD | Embeddings | Clustering |
|---|---|---|---|
| Modular | Pyannote (min_duration_on 0.20 s, min_duration_off 0.30 s) | ECAPA-TDNN (`speechbrain/spkrec-ecapa-voxceleb`), 3.0 s window, 1.5 s shift | SC-pNA (p = 0.20), eigengap speaker count, at least 2 speakers |
| DiariZen | built in | `pyannote/wespeaker-voxceleb-resnet34-LM` | VBx (AHC threshold 0.6, Fa 0.07, Fb 0.8, LDA 128, 20 iterations) |

DiariZen model: `BUT-FIT/diarizen-wavlm-large-s80-md`, code commit `510d2fe39cbf02e38b9e87ef2154e274d5ef9af0`.

Scoring: md-eval-22.pl, collar 0, overlapping speech included. Pooled DER = total error time / total scored time.

## Environments (`envs/`)

| Environment | Used for |
|---|---|
| `dowhy-env` | causal analysis |
| `base_new` | modular system |
| `diarizen` | DiariZen |
| `pyannote_baseline` | VAD |
| `brouhaha` | SNR and C50 |
| `asim_extract` | speaker similarity and F-ratio |

External tools: [DiariZen](https://github.com/BUTSpeechFIT/DiariZen), [Brouhaha](https://github.com/marianne-m/brouhaha-vad), SpeechBrain, Pyannote, dscore and md-eval-22.pl.

