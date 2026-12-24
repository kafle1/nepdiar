#!/bin/bash
# the added other-language check (ANALYSIS_PLAN.md addendum of 2026-12-07): prepare one language's
# IndicVoices calls exactly as the Nepali ones, keep the first 30 of the speaker-disjoint walk (20 for the two
# languages after hindi, by the addendum's 75-minute rule), then run
# the six configurations (estimated count only) and score them against both references.
#   scripts/real_nepali/run_iv_other.sh LANG prep|cpu|sherpa|spectral|silero|pyannote_style|pyannote31|community1|score     (LANG: hindi | bengali | maithili)
set -u
cd "$(dirname "$0")/../.." || exit 1
L=$1
export IV_DIR=data/iv_other/$L
ds=iv_$L
O=results/raw/rev_exp/$ds
PY="nice -n 10 ./.venv/bin/python"
floor() {  # runs write little; other jobs share this disk, so wait for room (up to 2 h) instead of dying
  local free waited=0
  while free=$(df -k / | awk 'NR==2 {print $4}'); [ "$free" -lt 1572864 ]; do
    [ $waited -ge 7200 ] && { echo "=== STOP: only $((free / 1048576)) GB free for 2 h ==="; exit 1; }
    [ $((waited % 600)) = 0 ] && echo "=== waiting for disk: $((free / 1048576)) GB free ==="
    sleep 30; waited=$((waited + 30))
  done
}
case $2 in
  prep)
    $PY -I scripts/real_nepali/prep_indicvoices.py $IV_DIR/raw_v1_train || exit 1
    $PY -I scripts/real_nepali/select_calls_iv.py || exit 1
    mv $IV_DIR/calls.txt $IV_DIR/calls_walk.txt && head -n $([ $L = hindi ] && echo 30 || echo 20) $IV_DIR/calls_walk.txt > $IV_DIR/calls.txt
    $PY -I scripts/real_nepali/sync_tight_iv.py > $IV_DIR/sync_tight.txt || exit 1
    $PY -I scripts/real_nepali/ref_quality_iv.py > $IV_DIR/ref_quality.txt || exit 1
    # keep audio only for the scored calls, so three languages fit on the disk
    for f in $IV_DIR/wav/*.wav $IV_DIR/wav8k/*.wav; do
      grep -qx "$(basename "$f" .wav)" $IV_DIR/calls.txt || rm -f "$f"
    done
    for f in $IV_DIR/raw_v1_train/*.wav; do
      b=$(basename "$f" .wav); grep -qx "${b%_[01]}" $IV_DIR/calls.txt || rm -f "$f"
    done
    echo "=== $L prepared: $(grep -c . $IV_DIR/calls.txt) calls ===" ;;
  cpu|sherpa|spectral|silero|pyannote_style)
    gs=$([ $2 = cpu ] && echo "sherpa spectral silero pyannote_style" || echo $2)
    for g in $gs; do
      floor
      MEETINGS=$IV_DIR/calls.txt scripts/rev_run_sims.sh $ds $IV_DIR wav $g . results/cache
    done ;;
  pyannote31|community1)
    # pyannote on Apple MPS grows memory per file, so 5 files per process
    rm -rf $O/batches_$2 && mkdir -p $O/batches_$2
    split -l 5 $IV_DIR/calls.txt $O/batches_$2/b_
    for b in $O/batches_$2/b_*; do
      floor
      MEETINGS=$b scripts/rev_run_sims.sh $ds $IV_DIR wav $2 . results/cache || exit 1
    done ;;
  score)
    for s in sherpa_onnx wespeaker_spectral wespeaker_spectral_silero pyannote_style pyannote31 community1; do
      for r in rttm rttm_tight; do
        sfx=$([ $r = rttm ] && echo "" || echo _tight)
        ./.venv/bin/python scripts/score.py --ref-dir $IV_DIR/$r --hyp-dir $O/${s}_rttm --uem-dir $IV_DIR/uem \
          --meetings-file $IV_DIR/calls.txt --system $s --dataset $ds$sfx --out-csv $O/scores_${s}$sfx.csv > /dev/null || exit 1
      done
    done
    echo "=== $L scored ===" ;;
  *) echo "unknown step $2" >&2; exit 2 ;;
esac
