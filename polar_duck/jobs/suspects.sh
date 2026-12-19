#!/bin/bash
# usage: suspects.sh (needs runs/short/{duck,duck_std} from short_test.sbatch) -- five short s1 runs (duck/duck_std from short_test.sbatch must exist) + the comparison after all five.
set -euo pipefail
D=/s/chopin/f/proj/fineET/fturner/abyme/polar_duck
mkdir -p $D/runs/slurm
ids=()
for spec in "seed1:arm=duck seed=1" "rel_std:arm=duck rel_std=true" "both_std:arm=duck_std rel_std=true" "whole_box:arm=duck whole_box=true" "filter5:arm=duck filter_rels=true"; do
  n=${spec%%:*}
  id=$(NAME=$n OV="${spec#*:}" sbatch --parsable --job-name=duck-short-$n $D/jobs/short_train.sbatch)  # env vars reach the job (--export=ALL default)
  ids+=($id)
  echo "$n $id"
done
dep=$(IFS=:; echo "${ids[*]}")
echo "compare $(sbatch --parsable --dependency=afterok:$dep $D/jobs/short_compare.sbatch)"
