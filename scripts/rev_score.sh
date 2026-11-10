#!/bin/bash
# score a rebuilt twin's runs with score.py and the same settings as score_english_sim.sh.
#   scripts/rev_score.sh DATASET SIMDIR PYTHON   -> results/raw/rev_exp/scores_<system>_<DATASET>.csv
set -e
cd "$(dirname "$0")/.."
ds=$1 SIM=$2 PY=$3
M=$SIM/conversations.txt
n_all=$(wc -l < $M | tr -d ' ')
for s in sherpa_onnx wespeaker_spectral wespeaker_spectral_silero pyannote_style pyannote31 community1; do
  n=$(ls results/raw/rev_exp/$ds/${s}_rttm/*.rttm | wc -l | tr -d ' ')
  [ "$n" = "$n_all" ] || { echo "$ds $s has $n/$n_all rttms" >&2; exit 1; }
  $PY scripts/score.py --ref-dir $SIM/rttm --hyp-dir results/raw/rev_exp/$ds/${s}_rttm --uem-dir $SIM/uem --meetings-file $M \
    --system $s --dataset $ds --out-csv results/raw/rev_exp/scores_${s}_${ds}.csv > /dev/null
  echo "scored $ds $s"
done
