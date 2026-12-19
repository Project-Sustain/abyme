#!/usr/bin/env bash
# Usage: bash fetch.sh [small|kilt|blink|wikidata|model|refined|genremap]   (default: all but genremap)
# Everything resumes: re-run the same group after an interruption.
set -euo pipefail

ROOT=/s/chopin/f/proj/fineET/fturner
RAW=$ROOT/data/duck/raw
export HF_HOME=$ROOT/.cache/huggingface XDG_CACHE_HOME=$ROOT/.cache
PY=$ROOT/envs/seedrec-cu130/bin/python

# Resumable download of $1 into dir $2, then check the size against the server's Content-Length.
get() {
  mkdir -p "$2"
  wget -c -nv --show-progress -P "$2" "$1"
  want=$(curl -sIL "$1" | tr -d '\r' | awk 'tolower($1)=="content-length:"{n=$2} END{print n}')
  have=$(stat -c%s "$2/$(basename "$1")")
  [ "$want" = "$have" ] || { echo "SIZE MISMATCH $1: want $want have $have" >&2; exit 1; }
}

small() {  # ~0.3 GB: GENRE ED sets (KILT format, with candidate titles) + Pershina AIDA candidates
  for n in ace2004 aquaint aida msnbc clueweb wiki; do get http://dl.fbaipublicfiles.com/GENRE/$n-test-kilt.jsonl "$RAW/genre"; done
  for n in aida-train aida-dev; do get http://dl.fbaipublicfiles.com/GENRE/$n-kilt.jsonl "$RAW/genre"; done
  [ -d "$RAW/PPRforNED" ] || git clone --depth 1 https://github.com/masha-p/PPRforNED "$RAW/PPRforNED"
}

kilt() {  # 37.3 GB, 5.9M pages
  get https://dl.fbaipublicfiles.com/KILT/kilt_knowledgesource.json "$RAW/kilt"
}

blink() {  # 11.4 GB train (9M pairs) + 12.6 MB dev
  get https://dl.fbaipublicfiles.com/KILT/blink-dev-kilt.jsonl "$RAW/blink"
  get https://dl.fbaipublicfiles.com/KILT/blink-train-kilt.jsonl "$RAW/blink"
}

wikidata() {  # 157.6 GB. 4 parallel range streams from the your.org mirror (~3 MB/s each), sha1 checked against the primary's checksum file.
  D=20261130
  F=wikidata-$D-all.json.gz
  U=https://dumps.wikimedia.your.org/wikidatawiki/entities/$D/$F
  OUT=$RAW/wikidata/$F
  mkdir -p "$RAW/wikidata"
  SIZE=157553147876 N=4
  Q=$(( (SIZE + N - 1) / N ))
  for i in $(seq 0 $((N - 1))); do
    (
      s=$((i * Q)); e=$((s + Q - 1)); [ $e -ge $((SIZE - 1)) ] && e=$((SIZE - 1))
      p=$OUT.part$i
      for try in $(seq 20); do  # append from wherever the part file stopped; finished parts exit at once
        have=$(stat -c%s "$p" 2>/dev/null || echo 0)
        [ $((s + have)) -gt $e ] && break
        curl -sSL --fail -r $((s + have))-$e "$U" >> "$p" || sleep 10
      done
      [ "$(stat -c%s "$p")" -eq $((e - s + 1)) ]
    ) &
  done
  wait   # bare wait hides subshell failures; the size check below catches them
  # The 4 parts are the final artefact (no concatenation); read with: cat $OUT.part{0..3} | pigz -dc
  [ "$(stat -c%s "$OUT".part{0..3} | paste -sd+ | bc)" = "$SIZE" ] || { echo "wikidata size mismatch" >&2; exit 1; }
  want=$(curl -sSL https://dumps.wikimedia.org/wikidatawiki/entities/$D/wikidata-$D-sha1sums.txt | awk -v f="$F" '$2==f{print $1}')
  have=$(cat "$OUT".part{0..3} | sha1sum | cut -d' ' -f1)
  [ "$want" = "$have" ] || { echo "wikidata sha1 mismatch: want $want have $have" >&2; exit 1; }
  echo "wikidata sha1 ok $have"
}

model() {  # 1.4 GB, safetensors only (tokenizer/config already cached)
  "$PY" -I -c "from huggingface_hub import snapshot_download as d; print(d('FacebookAI/roberta-large', allow_patterns=['model.safetensors']))"
}

refined() {  # ReFinED p(e|m) lmdb (1.4 GB, Wikipedia entity set); the paper's stage-1 prior (Freya chose it 2026-12-03)
  get https://s3.amazonaws.com/refined.public/2022_oct/wikipedia_data/pem.lmdb "$RAW/refined"
}

genremap() {  # opt-in: GENRE title->QID map (3.9 GB pickle; load only in a sandboxed python -I), only if KILT title joins fall short
  get https://dl.fbaipublicfiles.com/GENRE/lang_title2wikidataID-normalized_with_redirect.pkl "$RAW/genre"
}

for g in "${@:-small kilt blink wikidata model refined}"; do for h in $g; do "$h"; done; done
