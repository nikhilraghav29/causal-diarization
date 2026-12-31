#!/bin/bash
# DiariZen on DIHARD-III Eval (finished recordings are skipped)
#SBATCH --job-name=diarizen_eval_uemtrimmed
#SBATCH --output=logs/%j_stdout.log
#SBATCH --error=logs/%j_stderr.log
#SBATCH --partition=work
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=04:00:00

source /home/nikhil/miniconda3/etc/profile.d/conda.sh
conda activate diarizen
cd /mnt/raid0/data1/nikhil/projects/DiariZen

comm -23 \
  <(sort dihard3_eval_uemtrimmed_run/wav.scp) \
  <(for f in dihard3_eval_uemtrimmed_run/rttm_out/*.rttm; do
      id=$(basename "$f" .rttm)
      grep "^$id " dihard3_eval_uemtrimmed_run/wav.scp
    done | sort) \
  > dihard3_eval_uemtrimmed_run/wav_remaining.scp

echo "Remaining sessions: $(wc -l < dihard3_eval_uemtrimmed_run/wav_remaining.scp)"

DIARIZEN_HUB=/home/nikhil/.cache/huggingface/hub/models--BUT-FIT--diarizen-wavlm-large-s80-md/snapshots/a9b1b0e7974d96dcfd63af417e9da7ad8714040f
EMB_MODEL=/home/nikhil/.cache/huggingface/hub/models--pyannote--wespeaker-voxceleb-resnet34-LM/snapshots/837717ddb9ff5507820346191109dc79c958d614/pytorch_model.bin

python3 -u diarizen/pipelines/inference.py \
  --in_wav_scp dihard3_eval_uemtrimmed_run/wav_remaining.scp \
  --diarizen_hub "$DIARIZEN_HUB" \
  --embedding_model "$EMB_MODEL" \
  --seg_duration 16 --segmentation_step 0.1 --batch_size 32 \
  --apply_median_filtering \
  --clustering_method VBxClustering \
  --min_speakers 1 --max_speakers 20 \
  --ahc_criterion distance --ahc_threshold 0.6 \
  --Fa 0.07 --Fb 0.8 --lda_dim 128 --max_iters 20 \
  --rttm_out_dir dihard3_eval_uemtrimmed_run/rttm_out
