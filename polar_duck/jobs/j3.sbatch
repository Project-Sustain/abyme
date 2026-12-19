#!/bin/bash
#SBATCH --partition=peregrine-gpu
#SBATCH --qos=gpu_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=120G
#SBATCH --gres=gpu:a100-sxm4-80gb:1
#SBATCH --time=10:00:00
#SBATCH --output=/s/chopin/f/proj/fineET/fturner/abyme/polar_duck/runs/slurm/%x-%j.out
# Job name and ARM come from submit.sh (sbatch --job-name=duck-ARM-j3 --export=ALL,ARM=ARM).
: "${ARM:?set by submit.sh}"
ROOT=/s/chopin/f/proj/fineET/fturner
unset PYTHONPATH
export OMP_NUM_THREADS=4 HF_HOME=$ROOT/.cache/huggingface XDG_CACHE_HOME=$ROOT/.cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv  # cu130 needs driver >= 580
cd $ROOT
source $ROOT/abyme/polar_duck/jobs/chain.sh
j3 "$ARM"
