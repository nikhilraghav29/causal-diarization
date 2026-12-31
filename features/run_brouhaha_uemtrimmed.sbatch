#!/bin/bash
# Brouhaha SNR and C50 for DIHARD-III

#SBATCH --job-name=nikhil_brouhaha_uemtrimmed
#SBATCH --output=logs/%j_stdout.log
#SBATCH --error=logs/%j_stderr.log
#SBATCH --partition=work
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=04:00:00

BROUHAHA_DIR=/mnt/raid0/data1/nikhil/projects/causal_analysis/dihard3/brouhaha-vad
OUT_DIR=/mnt/raid0/data1/nikhil/projects/causal_analysis/dihard3/brouhaha_output_uemtrimmed
CKPT=$BROUHAHA_DIR/models/best/checkpoints/best.ckpt

DEV_FLAC=/mnt/raid0/data1/nikhil/projects/causal_analysis/uem_trimmed/dev/flac
EVAL_FLAC=/mnt/raid0/data1/nikhil/projects/causal_analysis/uem_trimmed/eval/flac

source /home/$USER/miniconda3/bin/activate brouhaha
cd $BROUHAHA_DIR

echo "=== Job started: $(date) on host $(hostname) ==="
nvidia-smi

echo "=== [$(date)] Processing DEV split (UEM-trimmed) ==="
python brouhaha/main.py apply \
    --data_dir $DEV_FLAC \
    --out_dir $OUT_DIR/dev \
    --model_path $CKPT \
    --ext flac
echo "=== [$(date)] DEV split done. Exit code: $? ==="

echo "=== [$(date)] Processing EVAL split (UEM-trimmed) ==="
python brouhaha/main.py apply \
    --data_dir $EVAL_FLAC \
    --out_dir $OUT_DIR/eval \
    --model_path $CKPT \
    --ext flac
echo "=== [$(date)] EVAL split done. Exit code: $? ==="
echo "=== Job finished: $(date) ==="
