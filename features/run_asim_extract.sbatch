#!/bin/bash
# Speaker similarity (A_sim) for DIHARD-III

#SBATCH --job-name=nikhil_asim_uemtrimmed
#SBATCH --output=/mnt/raid0/data1/nikhil/projects/causal_analysis/logs/%j_stdout.log
#SBATCH --error=/mnt/raid0/data1/nikhil/projects/causal_analysis/logs/%j_stderr.log
#SBATCH --partition=work
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=04:00:00

source /home/nikhil/miniconda3/etc/profile.d/conda.sh
conda activate asim_extract
cd /mnt/raid0/data1/nikhil/projects/causal_analysis

mkdir -p /mnt/raid0/data1/nikhil/projects/causal_analysis/logs

python -u extract_A_sim_uemtrimmed.py
