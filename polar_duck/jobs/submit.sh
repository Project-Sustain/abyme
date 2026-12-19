#!/bin/bash
# usage: submit.sh [ARM ...]   (default: duck cartesian notypes); chains j1 -> j2 -> j3 per arm with afterok.
set -euo pipefail
D=/s/chopin/f/proj/fineET/fturner/abyme/polar_duck
mkdir -p $D/runs/slurm
for arm in "${@:-duck cartesian notypes}"; do for a in $arm; do
  dep=()
  for n in 1 2 3; do
    id=$(sbatch --parsable --job-name=duck-$a-j$n --export=ALL,ARM=$a "${dep[@]}" $D/jobs/j$n.sbatch)
    dep=(--dependency=afterok:$id)
    echo "$a j$n $id"
  done
done; done
