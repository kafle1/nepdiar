#!/bin/bash
# rebuild every paper table from the released files, no audio needed.
#   scripts/rebuild_tables.sh            stats from the per-file scores in results/raw, then paper/tables/*.tex
#   scripts/rebuild_tables.sh --rescore  first rescore every set from the released RTTMs (needs .venv, see README)
# then `git status` shows any file that came out different.
cd "$(dirname "$0")/.." || exit 1
PY=python3
[ -x .venv/bin/python ] && PY=.venv/bin/python
set -e
if [ "$1" = "--rescore" ]; then
  scripts/score_ami_test.sh
  $PY scripts/corpus_der.py > results/corpus_der_ami_test.txt
  scripts/real_nepali/score_real.sh
  $PY scripts/real_nepali/report_real.py
  scripts/score_nepali_sim.sh
  scripts/score_english_sim.sh
fi
$PY scripts/sim_pair_test.py            # tab:twin, the pre-specified test
$PY scripts/posthoc_twin_subsets.py     # tab:subsets
$PY scripts/posthoc_twin_clustered.py   # tab:clustered, tab:clusteredconf
$PY scripts/real_nepali/sync_from_rttm.py  # the call sync numbers in the appendix
$PY paper/make_tables.py
git status --short results paper
