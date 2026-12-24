#!/bin/bash
# rebuild the paper tables from the released files, no audio needed. needs .venv (see README).
#   scripts/rebuild_tables.sh            stats from the per-file scores in results/raw, then paper/tables/*.tex
#   scripts/rebuild_tables.sh --rescore  first rescore every set from the released RTTMs
# then checks every table against paper/tables/SHA256SUMS.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
set -e
if [ "$1" = "--rescore" ]; then
  scripts/score_ami_test.sh
  $PY scripts/corpus_der.py > results/corpus_der_ami_test.txt
  scripts/real_nepali/score_real.sh
  $PY scripts/real_nepali/report_real.py
  scripts/score_nepali_sim.sh
  scripts/score_english_sim.sh
  for s in distinct other; do for c in "" _rn; do scripts/rev_score.sh eng${s}_sim$c data/english_sim_rev/$s $PY; done; done
fi
$PY scripts/sim_pair_test.py            # tab:twin, the pre-specified test
$PY scripts/posthoc_twin_subsets.py     # tab:subsets
$PY scripts/posthoc_twin_clustered.py   # tab:clustered, tab:clusteredconf
$PY scripts/real_nepali/sync_from_rttm.py  # the call sync numbers in the appendix
$PY scripts/posthoc_iv_paired.py         # tab:ivpaired
$PY scripts/posthoc_sim_miss_location.py  # tab:missloc
$PY paper/analysis/oracle_k_reached.py  # tab:oraclek
# tab:revtwin and tab:reveer, the exploratory checks
N='results/raw/scores_{sys}_nepali_sim{rn}.csv' E='results/raw/rev_exp/scores_{sys}_eng%s_sim{rn}.csv' D=data/english_sim_rev
$PY scripts/rev_pair_test.py results/rev_e1_pair_test.csv "$N" "$(printf "$E" distinct)" $D/distinct/conversations.tsv
$PY scripts/rev_pair_test.py results/rev_e3_nepali_vs_other_pair_test.csv "$N" "$(printf "$E" other)" $D/other/conversations.tsv
$PY scripts/rev_pair_test.py results/rev_e3_pair_test.csv "$(printf "$E" other)" "$(printf "$E" distinct)" $D/distinct/conversations.tsv
$PY scripts/rev_eer.py score results/raw/rev_exp/e2/trials.csv
# the word-aligned references and the confusion gap, from the per-conversation errors
$PY scripts/twin_word_ref.py stats
$PY scripts/posthoc_confusion_twins.py > /dev/null
$PY scripts/iv_languages.py > /dev/null  # the calls in other languages
$PY scripts/posthoc_iv_languages_paired.py > /dev/null
# tab:chars, tab:pausediag, tab:simref and tab:sexmix use their result files as shipped: their scripts need source audio
$PY paper/make_tables.py
shasum -a 256 -c paper/tables/SHA256SUMS
