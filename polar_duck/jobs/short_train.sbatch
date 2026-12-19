#!/bin/bash
#SBATCH --job-name=duck-short-train
#SBATCH --partition=peregrine-gpu
#SBATCH --qos=gpu_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=120G
#SBATCH --gres=gpu:a100-sxm4-80gb:1
#SBATCH --time=01:30:00
#SBATCH --output=/s/chopin/f/proj/fineET/fturner/abyme/polar_duck/runs/slurm/%x-%j.out
# One short s1 run (1562 steps x 128 = 200k pairs). Env: NAME (run dir name), OV (extra hydra overrides); the same seed gives the same data order.
: "${NAME:?set by suspects.sh}"
ROOT=/s/chopin/f/proj/fineET/fturner
PY=$ROOT/envs/seedrec-cu130/bin/python
unset PYTHONPATH
export OMP_NUM_THREADS=4 HF_HOME=$ROOT/.cache/huggingface XDG_CACHE_HOME=$ROOT/.cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
cd $ROOT
$PY -B -m abyme.polar_duck.train stage=s1 stage.steps=1562 n_val=2 run_dir=$ROOT/abyme/polar_duck/runs/short/$NAME $OV
