#!/bin/bash
#SBATCH --job-name=duck-short-compare
#SBATCH --partition=peregrine-gpu
#SBATCH --qos=gpu_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=120G
#SBATCH --gres=gpu:a100-sxm4-80gb:1
#SBATCH --time=01:00:00
#SBATCH --output=/s/chopin/f/proj/fineET/fturner/abyme/polar_duck/runs/slurm/%x-%j.out
# Compare the short s1 runs (one table: agents/scratch/duck-probe/short_test.md).
ROOT=/s/chopin/f/proj/fineET/fturner
PY=$ROOT/envs/seedrec-cu130/bin/python
unset PYTHONPATH
export OMP_NUM_THREADS=4 HF_HOME=$ROOT/.cache/huggingface XDG_CACHE_HOME=$ROOT/.cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd $ROOT
R=$ROOT/abyme/polar_duck/runs/short
PYTHONPATH=$ROOT $PY -B $ROOT/agents/scratch/duck-probe/short_test.py $(for n in duck seed1 duck_std rel_std both_std whole_box filter5; do echo $R/$n; done)
