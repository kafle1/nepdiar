# Analysis plan for NepDiar-Sim and its English twin

Committed here before any NepDiar-Sim or English twin DER was computed. At commit time no
`results/summary_nepali_sim*.csv` or `results/sim_pair_test.csv` existed, no simulated-set RTTM
had been scored, and no English twin system output existed at all. The plan itself was written
on 2026-10-16 at 01:18 (+0545); the amendment below was added later the same day, still before
any of those scores.

## Question

Does the language change DER when the recording setup is held fixed? NepDiar-Sim
(`data/nepali_sim/`) and its English twin (`data/english_sim/`, LibriSpeech dev-clean and
test-clean voices) share the same 30 conversation plans: speaker counts, turn order, gap and
overlap draws, rooms, room responses, noise clips and SNRs. The voices differ, and with them the
speakers, their recording channel, reading style and the sex mix of each conversation, so a
difference is not a pure language effect.

## Configurations

Six: S1 sherpa-onnx, S2a spectral + WebRTC VAD, S2b spectral + Silero VAD, S3 pyannote-style
ONNX, S4 pyannote 3.1, S5 pyannote community-1. Each runs with its final AMI settings and an
estimated speaker count. Oracle-count runs are descriptive only.

## Measure

Per-conversation DER with no collar, scored by `scripts/score.py` (pyannote.metrics 4.1, the UEM
covers the whole conversation).

## Tests

- Primary family (clean condition): for each configuration, d_i = DER(Nepali conversation i)
  minus DER(English twin i) over the 30 pairs. Report the mean of d and a 95% paired bootstrap
  percentile CI (resample the 30 pairs with replacement, 10,000 resamples, numpy
  `default_rng(0)`). Raw p is two-sided from the same bootstrap: 2 x min(share of resampled means
  <= 0, share >= 0), capped at 1. Holm-adjust the raw p across the 6 configurations.
- Secondary family (reverb + noise condition): the same test, with Holm across its own 6.
- Everything else (pooled DER, collar 0.25, JER, per speaker count, oracle runs, AMI comparison)
  is descriptive and gets no test.
- Output: `results/sim_pair_test.csv` with system, condition, mean diff, CI, raw p, Holm p.

## Amendment (2026-10-16, before any simulated-set score)

These do not change the tests above. They decide how the tests are read and add two checks.

- Smallest difference that matters: 2.0 DER points. A configuration whose 95% CI for the mean
  of d lies wholly inside (-2.0, +2.0) is read as "no practical difference". A CI that crosses
  either bound is read as inconclusive, even when the Holm p is above 0.05. A CI wholly outside
  is a practical difference. 2.0 points is larger than the 1.5-point gap between the two best
  systems on AMI test, so a smaller shift would not change which system a user picks.
- Sensitivity 1, shared English speakers: 20 LibriSpeech speakers appear in two twin
  conversations, so the 30 pairs are not fully independent. Group conversations that are
  linked through a shared English speaker (connected components), resample whole groups with
  replacement (10,000 resamples, `default_rng(0)`), and report the CI for the mean of d.
- Sensitivity 2, small-sample check: a paired sign-flip permutation test on the 30 values of d
  (10,000 random sign vectors, `default_rng(1)`, two-sided on the mean, p counted with the
  observed statistic included).
- Both sensitivity results are reported next to the primary ones. If they disagree with the
  primary reading, the paper says so.

## Addendum, 2026-12-07: IndicVoices calls in three other languages (added after the plan)

This check was not in the plan above. It was written after every Nepali result was known, and
before any call in these three languages was downloaded or scored. It is reported as an added,
descriptive check, never as a planned test.

- Question: on the same corpus and the same telephone channel, where do the Nepali call results
  sit among other languages, and does the tighter reference cut missed speech in every language
  the way it does in Nepali?
- Languages: Hindi, Bengali and Maithili, three Indo-Aryan languages close to Nepali. They were
  named in a note written on 2026-12-07 before any of their data was fetched. Source: only
  `v1_<Language>_train.tgz`, the release that gave 91 of the 92 Nepali calls.
- Calls: the "Conversation" files of that archive, prepared and filtered exactly as the Nepali
  calls (`prep_indicvoices.py`, then the speaker-disjoint walk of `select_calls_iv.py` in call-id
  order). Keep the first 30 calls of that walk, or all of them if there are fewer. The cap is for
  compute: the six configurations run at about 0.85 times real time one after another on this
  machine, so 90 calls of about three minutes is about four hours of work. If the first language
  takes more than 75 minutes of wall time, the other two are cut to the first 20 calls of the same
  walk. A language whose calls are not two 8 kHz sides of one call is dropped and reported.
- Systems: S1, S2a, S2b, S3, S4 and S5 with their final AMI settings and an estimated speaker
  count. No oracle-count runs.
- References: the transcript-segment reference and the tight reference of `sync_tight_iv.py`,
  same rules as for Nepali.
- Measures: pooled DER with no collar (sum of errors over sum of reference speech) and its miss,
  false alarm and confusion parts, per language, configuration and reference, with a 95%
  percentile CI from 10,000 bootstrap resamples of calls (numpy `default_rng(0)`). Also the
  share of transcript-reference speech that the energy rule of `ref_quality_iv.py` calls silent.
  Nepali is shown with all 92 calls and with the first 30 calls of its own walk.
- Reading: descriptive only, no tests between languages. Each language comes with its own
  speakers, region, recording batch and transcribers, so a difference between languages is not
  a language effect and the paper will not call it one.
- Change of the same day, before any of these calls was prepared or scored: the download runs at
  about 0.5 MB/s per archive here, so a full pass over the three archives (63 GB) would take more
  than a day. Each archive is therefore read from its start for its first 1.0 GB of compressed
  bytes only (`stream_indicvoices.py --max-gb 1.0`), and the call rule above is applied to the
  Conversation files found there. A call whose second side lies past that point is not complete
  and is not used. Position in the archive has nothing to do with how a system scores on a call.

## Addendum, 2026-12-24: word-aligned references for the twin (added after the plan)

This check was not in the plan above. It was written after every result on the twin was known, and
before any word alignment was computed. It is reported as an added check, never as a planned test.

- Question: the twin gap changes sign with the energy rule that marks speech edges. What does it look
  like when both references come from word alignments, as the AMI reference does?
- Aligner: one model for both languages, torchaudio 2.5.1's `MMS_FA` (Pratap et al., 2024), on the
  corpora's own transcripts, romanized with uroman 1.3.1.1 (`npi` and `eng`), lower case, letters and
  apostrophe only. A word that holds a digit, or has no letter left, becomes the model's wildcard
  token (2.2% of the Nepali words, none of the English). Each whole source recording is aligned, before any trim, gain, room or noise.
- Reference: a word runs from the start of its first token to the end of its last. Gaps under 300 ms
  between words are bridged, the bridge length the energy trim uses. Nothing is padded. The result is
  cut to the region the manifest placed and shifted to its place, as the +10 dB reference was. A
  recording that cannot be aligned leaves its placed regions out of scoring, and the count is reported.
- Scoring: the same system outputs, measure, 30 pairs, bootstrap and 2.0-point reading as the planned
  test, for DER and for its miss, false alarm and confusion parts, clean and reverb + noise, with the
  linked-speaker group bootstrap beside it. No p values and no change to the planned result.
- Sensitivity, all reported: bridges of 100 and 500 ms, and 50 ms added at both ends of every piece,
  because a CTC aligner tends to end words early. Also with the placed regions of recordings that hold
  a wildcard word left out of scoring, because a wildcard can take in the silence beside it.
- Quality of the aligner: mean token score per language, the share of aligned speech under the energy
  trim's threshold per language, and, for English, the distance of word edges from the published Montreal
  Forced Aligner alignments of the same LibriSpeech recordings. No such check exists for Nepali, and
  the paper will say so.
- Reading: the paper reports what this shows whichever way it falls. The two corpora still differ in
  speakers, devices and text, so a gap that remains is not a language effect.
