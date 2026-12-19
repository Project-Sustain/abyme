# Sourced by j1/j2/j3.sbatch and test_chain.sh: the one place that lists the commands. Run from fturner/.
# Each function: ARM [hydra overrides...]
set -euo pipefail
ROOT=${ROOT:-/s/chopin/f/proj/fineET/fturner}
PY=${PY:-$ROOT/envs/seedrec-cu130/bin/python}

run() { echo "=== $(date -Is) $*"; "$PY" -B -m "abyme.polar_duck.$1" "${@:2}"; }

j1() { local a=$1; shift
  run train arm=$a stage=s1 "$@"
}

j2() { local a=$1; shift
  run mine arm=$a stage=s1 "$@"
  run train arm=$a stage=s2 "$@"
}

j3() { local a=$1; shift
  run mine arm=$a stage=s2 "$@"
  run train arm=$a stage=s3 "$@"
  run eval arm=$a stage=s3 "$@"
  if [ "$a" = duck ]; then
    run eval arm=$a stage=s3 variant=nocand save_vecs=true "$@"  # also writes s3/entity_vecs.npy for qualitative
    run eval arm=$a stage=s3 variant=pershina "$@"
    run qualitative arm=$a stage=s3 "$@"
  fi
  run train arm=$a stage=aida "$@"
  run eval arm=$a stage=aida "$@"
  if [ "$a" = duck ]; then
    run eval arm=$a stage=aida variant=nocand "$@"
    run eval arm=$a stage=aida variant=pershina "$@"
  fi
}
