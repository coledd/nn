#!/bin/bash
# Retrains the examples' published seed runs from scratch and checks that
# each model (and the prosthetic hand's test output) is byte for byte the
# one the READMEs describe. See README.md here.
#
#   check.sh            compare against expected.sha256
#   check.sh --update   rewrite expected.sha256 from this run's results
#
# Runs whose data hasn't been prepared are skipped, not failed.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
EX=$ROOT/examples
EXPECTED=$HERE/expected.sha256
UPDATE=0
[ "${1:-}" = "--update" ] && UPDATE=1

OUT=$(mktemp -d "${TMPDIR:-/tmp}/check_examples.XXXXXX") || exit 1
trap 'rm -rf "${OUT:?}"' EXIT

for d in character_recognition gesture_recognition predictive_maintenance prosthetic_hand; do
  if ! make -s -C "$EX/$d" > "$OUT/build_$d.log" 2>&1; then
    echo "build failed: examples/$d (see below)"
    cat "$OUT/build_$d.log"
    exit 1
  fi
done

# name|example directory|files it needs|command. Each writes $OUT/<name>
# (a model's file name ends in .txt or .bin, since the trainers choose the
# format by it; the name in expected.sha256 doesn't).
RUNS=(
  "character_recognition_cnn|character_recognition|train.csv validation.csv|NN_SEED=2 ./train_cnn \$OUT/character_recognition_cnn.txt"
  "character_recognition_fc|character_recognition|train.csv validation.csv|NN_SEED=5 ./train_fc \$OUT/character_recognition_fc.txt"
  "gesture_recognition|gesture_recognition||NN_SEED=1 ./train \$OUT/gesture_recognition.txt"
  "predictive_maintenance|predictive_maintenance||NN_SEED=1 ./train \$OUT/predictive_maintenance.txt"
  "predictive_maintenance_present_only|predictive_maintenance||NN_SEED=1 ./train --present-only \$OUT/predictive_maintenance_present_only.txt"
  "prosthetic_hand|prosthetic_hand|features.csv|NN_SEED=1 ./train \$OUT/prosthetic_hand.bin && ./test \$OUT/prosthetic_hand.bin > \$OUT/prosthetic_hand_test"
)

ran=()
skipped=()
pids=()
for r in "${RUNS[@]}"; do
  IFS='|' read -r name dir needs cmd <<< "$r"
  missing=""
  for f in $needs; do
    [ -f "$EX/$dir/$f" ] || missing="$missing $f"
  done
  if [ -n "$missing" ]; then
    skipped+=("$name: no$missing in examples/$dir (see its README)")
    continue
  fi
  ran+=("$name")
  (cd "$EX/$dir" && OUT=$OUT bash -c "$cmd" > "$OUT/$name.log" 2>&1 || echo "$?" > "$OUT/$name.failed") &
  pids+=($!)
done
echo "retraining ${#ran[@]} runs in parallel (a few minutes)..."
wait "${pids[@]}"

# The file each checked result is in.
result() {
  for f in "$OUT/$1" "$OUT/$1.txt" "$OUT/$1.bin"; do
    [ -f "$f" ] && { echo "$f"; return; }
  done
  echo "$OUT/$1"
}
names=()
for n in "${ran[@]}"; do
  names+=("$n")
  [ "$n" = prosthetic_hand ] && names+=(prosthetic_hand_test)
done

bad=0
for n in "${ran[@]}"; do
  if [ -f "$OUT/$n.failed" ]; then
    echo "$n: FAILED to run (exit $(cat "$OUT/$n.failed")):"
    tail -5 "$OUT/$n.log"
    bad=1
  fi
done
[ $bad = 1 ] && exit 1

if [ $UPDATE = 1 ]; then
  tmp=$(mktemp) || exit 1
  [ -f "$EXPECTED" ] && cp "$EXPECTED" "$tmp"
  for n in "${names[@]}"; do
    grep -v "  $n\$" "$tmp" > "$tmp.new"
    echo "$(sha256sum < "$(result "$n")" | cut -d' ' -f1)  $n" >> "$tmp.new"
    mv "$tmp.new" "$tmp"
  done
  sort -k2 "$tmp" > "$EXPECTED"
  rm -f "$tmp"
  echo "updated expected.sha256 for: ${names[*]}"
else
  for n in "${names[@]}"; do
    want=$(awk -v n="$n" '$2 == n { print $1 }' "$EXPECTED")
    got=$(sha256sum < "$(result "$n")" | cut -d' ' -f1)
    if [ -z "$want" ]; then
      echo "$n: no expected checksum"
      bad=1
    elif [ "$want" = "$got" ]; then
      echo "$n: same"
    else
      echo "$n: DIFFERS"
      bad=1
    fi
  done
fi
for s in "${skipped[@]}"; do
  echo "skipped $s"
done
if [ $bad = 1 ]; then
  echo "Some results differ from the published ones."
  exit 1
fi
echo "${#names[@]} results checked, ${#skipped[@]} skipped."
