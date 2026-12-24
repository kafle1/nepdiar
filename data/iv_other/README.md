# IndicVoices calls in Hindi, Bengali and Maithili: diarization references

Two-speaker references for 30 Hindi, 20 Bengali and 20 Maithili phone calls from IndicVoices, for the
check added on 2026-12-07 (`ANALYSIS_PLAN.md`, first addendum). They are built like the 92 Nepali calls in
`data/indicvoices_ne_calls/`, and the limits listed there hold here too.

In each language's folder:

- `calls.txt`: the scored calls. `calls_walk.txt`: the full speaker-disjoint walk they are the start of.
- `rttm/`, `uem/`: the transcription segments of each side, and the full call.
- `rttm_tight/`: the same segments cut to the frames an energy rule calls speech on that side's own channel.
- `ref_quality.csv`, `sync.csv`, `tight.csv`: silence inside the segments, the sync check, and what the energy
  rule removes.

The calls come from the first 1.0 GB of each language's `v1_<Language>_train.tgz`. No audio, no speaker ids
and no speaker metadata are here. Rebuild: `scripts/real_nepali/stream_indicvoices.py` with `--max-gb 1.0`,
then `scripts/real_nepali/run_iv_other.sh`.

CC BY 4.0, as IndicVoices.
