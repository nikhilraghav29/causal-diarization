#!/bin/bash
# DiariZen on DISPLACE-M Dev
#SBATCH --job-name=diarizen_displace_m_dev
#SBATCH --output=/mnt/raid0/data1/nikhil/projects/DiariZen/displace_m_dev_run/logs/%j_stdout.log
#SBATCH --error=/mnt/raid0/data1/nikhil/projects/DiariZen/displace_m_dev_run/logs/%j_stderr.log
#SBATCH --partition=work
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=24:00:00

source /home/nikhil/miniconda3/etc/profile.d/conda.sh
conda activate diarizen
cd /mnt/raid0/data1/nikhil/projects/DiariZen

DIARIZEN_HUB=/home/nikhil/.cache/huggingface/hub/models--BUT-FIT--diarizen-wavlm-large-s80-md/snapshots/a9b1b0e7974d96dcfd63af417e9da7ad8714040f
EMB_MODEL=/home/nikhil/.cache/huggingface/hub/models--pyannote--wespeaker-voxceleb-resnet34-LM/snapshots/837717ddb9ff5507820346191109dc79c958d614/pytorch_model.bin

python3 -u diarizen/pipelines/inference.py \
  --in_wav_scp displace_m_dev_run/wav.scp \
  --diarizen_hub "$DIARIZEN_HUB" \
  --embedding_model "$EMB_MODEL" \
  --seg_duration 16 --segmentation_step 0.1 --batch_size 32 \
  --apply_median_filtering \
  --clustering_method VBxClustering \
  --min_speakers 1 --max_speakers 20 \
  --ahc_criterion distance --ahc_threshold 0.6 \
  --Fa 0.07 --Fb 0.8 --lda_dim 128 --max_iters 20 \
  --rttm_out_dir displace_m_dev_run/rttm_out
