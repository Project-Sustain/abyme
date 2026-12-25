#!/usr/bin/env bash
# English labels, comments and alternate names of YAGO's classes: 151 GB of zipped Turtle -> yago-class-text.ttl
# beside yago-taxonomy.ttl. One-off, ~10 min. Usage: bash scripts/yago_text.sh [data_root]
set -euo pipefail

V=${1:-${ABYME_DATA:-/s/chopin/f/proj/fineET/fturner/abyme/data}}/version_4.5
TAX=$V/data/yago-taxonomy.ttl
TMP=$(mktemp -d "$V/data/.yago-text.XXXX")
trap 'rm -rf "$TMP"' EXIT

# YAGO puts one tab-separated triple on a line, with the same prefixed names in every file
extract() {
  unzip -p "$V/archive/yago-4.5.0.2.zip" "$1" |
    LC_ALL=C grep -aE $'\t(rdfs:label|rdfs:comment|schema:alternateName)\t.*"@en\t' |
    awk -F'\t' 'NR==FNR { if ($2 == "rdfs:subClassOf") { c[$1]; c[$3] } next } $1 in c' "$TAX" - > "$TMP/$1"
}

extract yago-facts.ttl & a=$!
extract yago-beyond-wikipedia.ttl & b=$!
wait $a
wait $b

{ grep '^@prefix' "$TAX"; LC_ALL=C sort -u "$TMP"/*.ttl; } > "$TMP/out"
mv "$TMP/out" "$V/data/yago-class-text.ttl"
wc -l "$V/data/yago-class-text.ttl"
