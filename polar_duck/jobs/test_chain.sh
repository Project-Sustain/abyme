#!/bin/bash
# CPU integration test of chain.sh on toy data: j1..j3 for duck and notypes, then report.py. Prints "ok" at the end.
set -euo pipefail
ROOT=/s/chopin/f/proj/fineET/fturner
export PY=$ROOT/envs/seedrec-cu130/bin/python CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 HF_HOME=$ROOT/.cache/huggingface XDG_CACHE_HOME=$ROOT/.cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset PYTHONPATH
cd $ROOT
T=$(mktemp -d)
SECONDS=0
$PY -B - $T <<'PYEOF'
import sys, polars as pl
from abyme.polar_duck import norm_mention
from abyme.polar_duck.test_mine import toy
T = sys.argv[1]
toy(T)
d = T + "/data/duck/"
ent = pl.read_parquet(d + "entities.parquet")
pl.read_parquet(d + "blink_train.parquet").write_parquet(d + "blink_dev.parquet")  # s1-s3 validation
pl.DataFrame(dict(mention=[norm_mention(t) for t in ent["title"]], cands=[[w + 1, w + 2, w + 3] for w in ent["wikipedia_id"]])).write_parquet(d + "priors.parquet")
# qualitative looks relations up by label; entity titles it wants are absent (it warns and goes on)
labels = ["flag", "sport", "director", "member of political party", "member of sports team", "cast member"]
p = pl.read_parquet(d + "properties.parquet")
p.with_columns(label=pl.Series(labels + p["label"].to_list()[6:])).write_parquet(d + "properties.parquet")
PYEOF
# stage.* overrides must suit all four stages: 4 steps of 2 x 4 mentions, no entity cap
OV=(root=$T model_name=$T/tiny workers=0 k=8 n_e=32 n_r=64 n_m_eval=32 enc_batch=8 lr=1e-3 n_val=2 n_val_mentions=30 n_val_random=20 log_every=2
    stage.batch=4 stage.accum=2 stage.cap=null stage.n_m=32 stage.steps=4)
source $ROOT/abyme/polar_duck/jobs/chain.sh
for arm in duck notypes; do for j in j1 j2 j3; do $j $arm "${OV[@]}"; done; done
$PY -B -m abyme.polar_duck.report --runs $T/abyme/polar_duck/runs | tee $T/report.txt
grep -q "Duck (Wikipedia)" $T/report.txt && grep -q "Duck - notypes" $T/report.txt
echo "ok (${SECONDS}s, $T)"
