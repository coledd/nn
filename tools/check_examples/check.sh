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

# Only the programs the runs use: a plain make would also prepare the
# data, downloading the dataset if it's missing.
for t in "anomaly_detection train test" "battery_state_of_charge train test" "character_recognition train_cnn train_fc" "fall_detection train_rnn test" "gesture_recognition train" "heart_rhythm train test" \
         "image_classification train test" "object_detection train test" "predictive_maintenance train" \
         "prosthetic_hand train test" "wake_word_detection train_cnn test"; do
  set -- $t
  d=$1
  shift
  if ! make -s -C "$EX/$d" "$@" > "$OUT/build_$d.log" 2>&1; then
    echo "build failed: examples/$d (see below)"
    cat "$OUT/build_$d.log"
    exit 1
  fi
done

# name|example directory|files it needs|command. Each writes $OUT/<name>
# (a model's file name ends in .txt or .bin, since the trainers choose the
# format by it; the name in expected.sha256 doesn't), and some the test
# program's output too, as $OUT/<name>_test.
RUNS=(
  "anomaly_detection|anomaly_detection||NN_SEED=1 ./train \$OUT/anomaly_detection.txt && NN_SEED=1 ./test \$OUT/anomaly_detection.txt > \$OUT/anomaly_detection_test"
  "battery_state_of_charge|battery_state_of_charge|data/LG_HG2_Original_Dataset_McMasterUniversity_Jan_2020/25degC/551_UDDS.csv|NN_SEED=1 ./train data \$OUT/battery_state_of_charge.txt && NN_SEED=1 ./test \$OUT/battery_state_of_charge.txt data > \$OUT/battery_state_of_charge_test"
  "character_recognition_cnn|character_recognition|train.csv validation.csv|NN_SEED=2 ./train_cnn \$OUT/character_recognition_cnn.txt"
  "character_recognition_fc|character_recognition|train.csv validation.csv|NN_SEED=5 ./train_fc \$OUT/character_recognition_fc.txt"
  "fall_detection|fall_detection||NN_SEED=2 ./train_rnn \$OUT/fall_detection.txt && NN_SEED=2 ./test \$OUT/fall_detection.txt > \$OUT/fall_detection_test"
  "gesture_recognition|gesture_recognition||NN_SEED=1 ./train \$OUT/gesture_recognition.txt"
  "heart_rhythm|heart_rhythm|dataset/100.dat|NN_SEED=1 ./train dataset \$OUT/heart_rhythm.txt && NN_SEED=1 ./test --adapt \$OUT/heart_rhythm.txt dataset > \$OUT/heart_rhythm_test"
  "image_classification|image_classification|train.csv validation.csv test.csv test_oxford.csv test_oxford_labels.txt|NN_SEED=3 ./train \$OUT/image_classification.txt && ./test \$OUT/image_classification.txt > \$OUT/image_classification_test"
  "object_detection|object_detection|train.csv validation.csv test.csv validation_boxes.txt test_boxes.txt|NN_SEED=2 ./train \$OUT/object_detection.txt && ./test \$OUT/object_detection.txt > \$OUT/object_detection_test"
  "predictive_maintenance|predictive_maintenance||NN_SEED=1 ./train \$OUT/predictive_maintenance.txt"
  "predictive_maintenance_present_only|predictive_maintenance||NN_SEED=1 ./train --present-only \$OUT/predictive_maintenance_present_only.txt"
  "prosthetic_hand|prosthetic_hand|features.csv|NN_SEED=1 ./train \$OUT/prosthetic_hand.bin && ./test \$OUT/prosthetic_hand.bin > \$OUT/prosthetic_hand_test"
  "wake_word_detection|wake_word_detection|train.csv validation.csv test.csv|NN_SEED=1 ./train_cnn \$OUT/wake_word_detection.txt && ./test \$OUT/wake_word_detection.txt > \$OUT/wake_word_detection_test"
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
echo "retraining ${#ran[@]} runs in parallel (about 20 minutes)..."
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
  [ -f "$OUT/${n}_test" ] && names+=("${n}_test")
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
