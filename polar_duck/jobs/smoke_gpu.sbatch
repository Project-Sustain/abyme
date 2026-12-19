#!/bin/bash
#SBATCH --job-name=duck-smoke
#SBATCH --partition=peregrine-gpu
#SBATCH --qos=gpu_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=120G
#SBATCH --gres=gpu:a100-sxm4-80gb:1
#SBATCH --time=01:00:00
#SBATCH --output=/s/chopin/f/proj/fineET/fturner/abyme/polar_duck/runs/slurm/%x-%j.out
# Full-size smoke (plan "GPU runs" 1): s/step and peak memory with grad_ckpt false/true, then encode throughput.
ROOT=/s/chopin/f/proj/fineET/fturner
PY=$ROOT/envs/seedrec-cu130/bin/python
unset PYTHONPATH
export OMP_NUM_THREADS=4 HF_HOME=$ROOT/.cache/huggingface XDG_CACHE_HOME=$ROOT/.cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
cd $ROOT
RUN=$ROOT/abyme/polar_duck/runs/smoke
OV="arm=duck stage=s1 stage.steps=20 log_every=1 n_val=1 n_val_mentions=500 n_val_random=5000 run_dir=$RUN"  # n_val=1: validate once, at the end

for g in false true; do  # the second run happens even if the first OOMs
  echo "=== grad_ckpt=$g"
  $PY -B -m abyme.polar_duck.train $OV grad_ckpt=$g || echo "FAILED grad_ckpt=$g"
  cp $RUN/s1/train_log.jsonl $RUN/train_log_ckpt_$g.jsonl 2>/dev/null || true
  rm -f $RUN/s1/train_log.jsonl
done

# mine.py cannot be limited, so time the encoder alone on 50k entities (needs the best.pt a run above wrote)
$PY -B - <<PYEOF
import time, torch
from hydra import compose, initialize_config_dir
from abyme.polar_duck import mine, train
with initialize_config_dir("$ROOT/abyme/polar_duck/conf", version_base="1.3"):
    cfg = compose("config", overrides="$OV".split())
kb = train.load_kb(cfg)
kb.titles, kb.texts = kb.titles.head(50_000), kb.texts.head(50_000)
tok, model, _, dev = mine.load_trained(cfg)
t = time.time(); mine.encode_kb(model, tok, kb, cfg.n_e, cfg.enc_batch, dev, cfg.workers); s = time.time() - t
print(f"encode throughput: {50_000 / s:.0f} entities/s ({s:.0f}s for 50k; 5.9M entities ~ {5.9e6 / (50_000 / s) / 3600:.1f} h)")
PYEOF

echo "=== summary"
nvidia-smi --query-gpu=driver_version --format=csv,noheader
for g in false true; do
  echo "grad_ckpt=$g"; tail -n 2 $RUN/train_log_ckpt_$g.jsonl 2>/dev/null || echo "  no log"
done
