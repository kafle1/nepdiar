#!/bin/bash
# the six configurations on a rebuilt twin, with the same runners and settings as run_english_sim.sh, estimated k only.
#   scripts/rev_run_sims.sh DATASET SIMDIR WAVSUB GROUP ENVDIR CACHEDIR
# DEVICE=cpu runs S4/S5 on the CPU; the default is mps, like the original twin.
# GROUP: sherpa | spectral | silero | pyannote_style | pyannote31 | community1. Outputs go to results/raw/rev_exp/DATASET.
set -u
cd "$(dirname "$0")/.." || exit 1
ds=$1 SIM=$2 WAV=$2/$3 G=$4 ENV=$5 C=$6
M=${MEETINGS:-$SIM/conversations.txt}  # MEETINGS: one-file list, so a growing pyannote process never dies mid-file
O=results/raw/rev_exp/$ds
W="--wav-dir $WAV --suffix .wav --meetings-file $M"
PY="$ENV/.venv/bin/python -u"
FAST="--num-threads ${ONNX_THREADS:-4} --timing-note ${ONNX_THREADS:-4}-threads-not-a-timing-run"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1  # shared machine: no spinning thread pools
mkdir -p $O
echo "=== $ds $G started $(date) ==="
case $G in
  sherpa) $PY scripts/run_sherpa_onnx.py $W $FAST --threshold 1.1 --out-dir $O/sherpa_onnx_rttm --timing-csv $O/sherpa_onnx_timing.csv ;;
  spectral) $PY scripts/run_wespeaker_spectral.py $W --out-dir $O/wespeaker_spectral_rttm --timing-csv $O/wespeaker_spectral_timing.csv ;;
  silero) $PY scripts/run_wespeaker_spectral.py $W --vad silero --out-dir $O/wespeaker_spectral_silero_rttm --timing-csv $O/wespeaker_spectral_silero_timing.csv ;;
  pyannote_style)
    $PY scripts/run_pyannote_style.py extract $W --threads ${ONNX_THREADS:-4} --cache-dir $C/pyannote_style_$ds --timing-csv $O/pyannote_style_extract_timing.csv --timing-note ${ONNX_THREADS:-4}-threads-not-a-timing-run &&
    $PY scripts/run_pyannote_style.py cluster --cache-dir $C/pyannote_style_$ds --meetings-file $M --out-dir $O/pyannote_style_rttm --threshold 0.7 --min-cluster-size 12 --min-clean-ratio 0.2 ;;
  pyannote31) $ENV/.venv-pyannote3/bin/python -u scripts/run_pyannote_gated.py --model 3.1 --device ${DEVICE:-mps} --threads ${THREADS:-2} $W --out-dir $O/pyannote31_rttm --timing-csv $O/pyannote31_timing.csv --timing-note ${DEVICE:-mps} ;;
  community1) $ENV/.venv-pyannote/bin/python -u scripts/run_pyannote_gated.py --model community-1 --device ${DEVICE:-mps} --threads ${THREADS:-2} $W --out-dir $O/community1_rttm --timing-csv $O/community1_timing.csv --timing-note ${DEVICE:-mps} ;;
  *) echo "unknown group $G" >&2; exit 2 ;;
esac
rc=$?
echo "=== $ds $G finished $(date), exit=$rc ==="
exit $rc
