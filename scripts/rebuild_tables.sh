#!/bin/bash
# rebuild the paper tables from the released files, no audio needed.
#   scripts/rebuild_tables.sh            stats from the per-file scores in results/raw, then paper/tables/*.tex
#   scripts/rebuild_tables.sh --rescore  first rescore every set from the released RTTMs (needs .venv, see README)
# then checks every table against paper/tables/SHA256SUMS.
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
$PY scripts/posthoc_iv_paired.py         # tab:ivpaired
$PY scripts/posthoc_sim_miss_location.py  # tab:missloc
$PY paper/analysis/oracle_k_reached.py  # tab:oraclek
# tab:chars, tab:pausediag, tab:simref and tab:sexmix use their result files as shipped: their scripts need source audio
$PY paper/make_tables.py
shasum -a 256 -c paper/tables/SHA256SUMS
