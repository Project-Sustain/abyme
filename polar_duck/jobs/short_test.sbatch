#!/bin/bash
#SBATCH --job-name=duck-short
#SBATCH --partition=peregrine-gpu
#SBATCH --qos=gpu_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=120G
#SBATCH --gres=gpu:a100-sxm4-80gb:1
#SBATCH --time=02:00:00
#SBATCH --output=/s/chopin/f/proj/fineET/fturner/abyme/polar_duck/runs/slurm/%x-%j.out
# Matched short test: duck vs duck_std, stage s1, 1562 steps x 128 = 200k pairs, same seed (same data order); then the probe comparison.
ROOT=/s/chopin/f/proj/fineET/fturner
PY=$ROOT/envs/seedrec-cu130/bin/python
unset PYTHONPATH
export OMP_NUM_THREADS=4 HF_HOME=$ROOT/.cache/huggingface XDG_CACHE_HOME=$ROOT/.cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
cd $ROOT
for a in duck duck_std; do
  $PY -B -m abyme.polar_duck.train arm=$a stage=s1 stage.steps=1562 n_val=2 run_dir=$ROOT/abyme/polar_duck/runs/short/$a || echo "FAILED $a"
done
RUNS=$ROOT/abyme/polar_duck/runs/short
PYTHONPATH=$ROOT $PY -B $ROOT/agents/scratch/duck-probe/short_test.py $RUNS/duck $RUNS/duck_std
