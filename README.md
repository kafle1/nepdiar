# NepDiar

Do the open-source speaker diarization systems that work on English meetings hold up on Nepali?
This repo is the benchmark that checks, with the code, references and system outputs to rerun it.

Five systems (six setups) that run on a laptop are tuned on AMI dev, checked on the 16-meeting AMI
test set, then run unchanged on:

- Indic DiarBench, Nepali: 25 clips of online-meeting conversation, 3 to 6 speakers.
- IndicVoices, Nepali phone calls: 92 two-party calls (5.07 h), no speaker in more than one call.
- NepDiar-Sim: 30 simulated Nepali conversations (2, 3 and 4 speakers) built from OpenSLR 54 read
  speech, in a clean and a reverb + noise condition.
- English twin: the same 30 conversation plans (turn order, pauses, overlaps, rooms, noise, SNR) with
  LibriSpeech voices instead of Nepali ones. Comparing each Nepali conversation with its twin holds
  the recording setup fixed.
- IndicVoices calls in three other languages: 30 Hindi, 20 Bengali and 20 Maithili, for a check added
  after the plan (`data/iv_other/`).
- Two more English twins, added at revision for exploratory checks: one with no LibriSpeech speaker
  used twice, and one built from LibriSpeech's "other" partitions (`data/english_sim_rev/`).

Scoring is DER and JER from `pyannote.metrics` (no collar and 0.25 s collar, overlap scored, inside
each set's UEM). The main test, fixed in `ANALYSIS_PLAN.md` (commit ea7664f) before any simulated set
was scored, is the paired DER difference between each NepDiar-Sim conversation and its English twin,
per configuration, with a 10,000-resample bootstrap and Holm's correction (`scripts/sim_pair_test.py`).

## Results

DER, no collar, lower is better.

- AMI test: S4 (pyannote 3.1) scores 18.81% pooled DER against its published 18.8%, which checks
  the scoring chain (`results/corpus_der_ami_test.txt`).
- Clean simulated audio: four configurations do worse on Nepali than on the English twin, S1 by
  6.92 points, S5 by 9.75, S3 by 11.91 and S4 by 13.79 (mean paired
  difference over 30 pairs, Holm-corrected, `results/sim_pair_test.csv`). S2a and S2b are
  inconclusive: their intervals cross the 2-point margin.
- Post hoc, most of that gap is missed speech near the edges of the simulated reference's speech,
  and its size depends on how those edges are drawn (`results/sim_reference_sensitivity.csv`). It
  does not show that Nepali speech is harder to diarize.
- References cut from word alignments, a check added after the plan (`results/twin_word_ref.csv`), give all
  six configurations a gap of 6.55 to 14.37 points on clean audio, made of other errors. In seconds of error,
  missed speech and false alarm are then nearly level between the languages for S1, S3, S4 and S5, and what
  remains is speaker confusion, mostly in S3 and S4. Part of that follows the mix of women and men
  (`results/posthoc_confusion_twins.csv`).
- Exploratory checks added at revision, not in the analysis plan: a twin with no English speaker used
  twice and a twin from LibriSpeech's "other" partitions give the same clean-audio readings for all six
  configurations (`results/rev_e1_pair_test.csv`, `results/rev_e3_*.csv`). With no reuse, S1 under reverb
  + noise moves from inconclusive to a difference. A speaker verification test puts each embedder's EER
  1.6 to 2.0 points higher on Nepali, but every interval includes zero (`results/rev_e2_eer.csv`).
- Real phone calls: transcript segments count pauses as speech. Cut to the speech on each speaker's own
  channel, they bring the miss of S3, S4 and S5 on the 92 Nepali calls from 13-14% to 3-4%, and S2b drops from
  level with them to well behind. The Hindi, Bengali and Maithili calls show the same
  (`results/iv_languages.csv`, `results/posthoc_iv_languages_paired.csv`).
- Real Nepali sets (descriptive only): every configuration confuses speakers more on Indic
  DiarBench than on AMI test (`results/corpus_der_nepali_real.txt`).

## Citation

The paper is in [`paper/main.pdf`](paper/main.pdf) and uses version 1.1.0 of this repo. Version 1.0.1 is archived at
https://doi.org/10.5281/zenodo.23412673. The concept DOI https://doi.org/10.5281/zenodo.23412010
always points to the latest version. To cite the code and data, use `CITATION.cff`.

## Systems

| | System | Runner | Env |
|---|---|---|---|
| S1 | sherpa-onnx: pyannote segmentation-3.0 + WeSpeaker ResNet34-LM, agglomerative clustering | `scripts/run_sherpa_onnx.py` | `.venv` |
| S2a | WeSpeaker embeddings + NME-SC spectral clustering, WebRTC VAD | `scripts/run_wespeaker_spectral.py` | `.venv` |
| S2b | same as S2a with Silero VAD (`--vad silero`) | `scripts/run_wespeaker_spectral.py` | `.venv` |
| S3 | the pyannote 3.1 recipe rebuilt on ONNX, no torch | `scripts/run_pyannote_style.py` | `.venv` |
| S4 | pyannote/speaker-diarization-3.1, released settings | `scripts/run_pyannote_gated.py --model 3.1` | `.venv-pyannote3` |
| S5 | pyannote/speaker-diarization-community-1, released settings | `scripts/run_pyannote_gated.py --model community-1` | `.venv-pyannote` |

Each system also has an "oracle k" run that is given the true number of speakers.

## Setup

Python 3.12, [uv](https://docs.astral.sh/uv/), and ffmpeg 4 on PATH (or set `FFMPEG`, with `ffprobe`
next to it). Results were made on an Apple M3 Pro.

```
uv venv .venv --python 3.12            && uv pip install --python .venv -r requirements.txt
uv venv .venv-pyannote3 --python 3.12  && uv pip install --python .venv-pyannote3 -r requirements-pyannote3.txt
uv venv .venv-pyannote --python 3.12   && uv pip install --python .venv-pyannote -r requirements-pyannote.txt
uv venv .venv-sim --python 3.12        && uv pip install --python .venv-sim -r requirements-sim.txt
scripts/get_models.sh
```

`.venv` runs S1 to S3 and everything else, `.venv-pyannote3` is pyannote.audio 3.3.2 (S4),
`.venv-pyannote` is pyannote.audio 4.0.7 (S5), and `.venv-sim` is pyroomacoustics for the NepDiar-Sim
`rooms` stage. `scripts/get_models.sh` fetches and sha256-checks the ONNX models from the sherpa-onnx
releases and writes the derived copies S1 and S3 use.

S4 and S5 are gated on Hugging Face. Accept the terms for `pyannote/speaker-diarization-3.1`,
`pyannote/segmentation-3.0` and `pyannote/speaker-diarization-community-1`, then set `HF_TOKEN`, run
`huggingface-cli login`, or pass `--hf-token`.

## Data

No audio is in this repo. It goes under `data/`.

AMI, Mix-Headset, BUT test (16) and dev (18) splits. References, UEMs and meeting lists in
`ref/ami/` are from github.com/BUTSpeechFIT/AMI-diarization-setup at commit
`2509d8933721023fab4def2618aabd5c28eb82e9` (`only_words` references). Audio comes from the
Edinburgh mirror, checked against `ref/ami/audio.sha256`:

```
.venv/bin/python scripts/get_ami.py
.venv/bin/python scripts/get_ami.py --meetings-file ref/ami/dev.meetings.txt
```

Indic DiarBench, Nepali: download `Nepali/test-00000-of-00001.parquet` from
https://huggingface.co/datasets/sarvamai/indic-diarbench at revision
`92877bad8aab6e598167d91c6ee02aa8ca6ede09`, the one the paper used, as
`data/nepali_real/diarbench/Nepali_test-00000-of-00001.parquet`, then check and convert it (`git diff`
checks the references it writes):

```
R=92877bad8aab6e598167d91c6ee02aa8ca6ede09
curl -L -o data/nepali_real/diarbench/Nepali_test-00000-of-00001.parquet \
  https://huggingface.co/datasets/sarvamai/indic-diarbench/resolve/$R/Nepali/test-00000-of-00001.parquet
echo "14c4a2acc50c52119012418280193abe650ba0ab0cd5d3ab1ef04e3f95a93b3a  data/nepali_real/diarbench/Nepali_test-00000-of-00001.parquet" | shasum -a 256 -c
uv run --no-project --with pyarrow --with numpy --with soundfile python -I scripts/real_nepali/prep_diarbench.py
```

IndicVoices, Nepali (https://huggingface.co/datasets/ai4bharat/IndicVoices): only the
"Conversation" files are streamed out of the release archives. The v1 train archive is 23.7 GB. The
92 scored calls are in `data/nepali_real/indicvoices/calls.txt` (91 from v1 train, 1 from v2 valid).
The cleaned references also ship on their own in `data/indicvoices_ne_calls/`, with how the calls were
picked. The archives have no published checksums, and we did not record ours.

The prep step converts all 201 paired calls and lists them in `calls_all.txt`. It does not touch
`calls.txt`, so every later step still scores the 92. The last line below redoes the pick from the
full list, and `git diff data/nepali_real/indicvoices/calls.txt` should then show no change.

```
U=https://iv-release.objectstore.e2enetworks.net/dmu_release
.venv/bin/python scripts/real_nepali/stream_indicvoices.py $U/v1_Nepali_train.tgz data/nepali_real/indicvoices/raw_v1_train
.venv/bin/python scripts/real_nepali/stream_indicvoices.py $U/v2_Nepali_valid.tgz data/nepali_real/indicvoices/raw_v2_valid
.venv/bin/python -I scripts/real_nepali/prep_indicvoices.py data/nepali_real/indicvoices/raw_v1_train data/nepali_real/indicvoices/raw_v2_valid
.venv/bin/python -I scripts/real_nepali/select_calls_iv.py
```

## Rebuild NepDiar-Sim

`data/nepali_sim/` has the references, manifests and checksums. `data/nepali_sim/release/` is the
standalone package.

1. Put `asr_nepali_0.zip` to `asr_nepali_3.zip` from https://www.openslr.org/54/ in
   `data/slr54/zips/`, and `DKITCHEN_16k.zip`, `DLIVING_16k.zip`, `DWASHING_16k.zip`,
   `OOFFICE_16k.zip`, `OHALLWAY_16k.zip` from https://zenodo.org/records/1227121 in
   `data/demand/zips/`. Leave them zipped. Check them from the repo root:
   `shasum -a 256 -c data/nepali_sim/sources.sha256`
2. Copy in the room impulse responses used for the published checksums:
   `cp data/nepali_sim/release/rirs.npz data/nepali_sim/rirs.npz`
   (or remake them from fixed seeds with pyroomacoustics 0.10.1:
   `.venv-sim/bin/python scripts/make_nepali_sim.py rooms`).
3. Render both conditions:
   ```
   .venv/bin/python scripts/make_nepali_sim.py render_clean
   .venv/bin/python scripts/make_nepali_sim.py render_rn
   ```
4. Compare `data/nepali_sim/wav/SHA256SUMS` with `data/nepali_sim/wav.SHA256SUMS`, and
   `wav_rn/SHA256SUMS` with `wav_rn.SHA256SUMS`.

The `stats`, `plan` and `check_nepali_speakers.py` stages remake the manifests, only needed to change
the design.

## Rebuild the English twin

`data/english_sim/` has the references, manifests, trimmed LibriSpeech regions and audio checksums.
`data/english_sim/release/` is the standalone package.

1. Download `dev-clean.tar.gz` and `test-clean.tar.gz` from https://www.openslr.org/12/ and unpack
   both into `data/librispeech/`, so it holds `LibriSpeech/dev-clean`, `LibriSpeech/test-clean` and
   `LibriSpeech/SPEAKERS.TXT`. The DEMAND zips are the same as above.
2. Do NepDiar-Sim step 2, then rekey the room responses (this rewrites identical manifests):
   `.venv/bin/python scripts/make_english_sim.py plan`
3. Render both conditions:
   ```
   .venv/bin/python scripts/make_english_sim.py render_clean
   .venv/bin/python scripts/make_english_sim.py render_rn
   ```
4. Compare `data/english_sim/wav/SHA256SUMS` and `wav_rn/SHA256SUMS` with the lists in
   `data/english_sim/release/wav_sha256/`.

## Rebuild the two revision twins

`data/english_sim_rev/README.md` fetches only the LibriSpeech speakers they use and renders both conditions
with `scripts/rev_twin.py`, which runs `make_english_sim.py` unchanged on another speaker pool.

## Word-aligned references for the twin

A check added on 2026-12-24, after the plan and before any word was aligned (`ANALYSIS_PLAN.md`, last
addendum). It needs OpenSLR 54's `utt_spk_text.tsv` in `data/slr54/`, the LibriSpeech folders above and, for
the last line, `librispeech_alignments.zip` from https://zenodo.org/records/2619474 in `data/mfa/`.

```
.venv-pyannote3/bin/python scripts/align_words.py nepali    # results/word_align/nepali.tsv, hours on a laptop CPU
.venv-pyannote3/bin/python scripts/align_words.py english
.venv/bin/python scripts/twin_word_ref.py score             # references, per-conversation errors, aligner quality
.venv/bin/python scripts/twin_word_ref.py stats             # results/twin_word_ref.csv, no audio needed
.venv/bin/python scripts/word_align_vs_vad.py               # a speech detector's view of the same recordings
.venv/bin/python scripts/word_align_vs_mfa.py               # results/word_align_vs_mfa.csv
```

The aligned word times ship in `results/word_align/`, with no transcript text.

## Rerun and score

Runners skip any recording whose RTTM already exists, so delete the matching
`results/raw/.../*_rttm/` folder for a fresh run. Outputs go to `results/raw/`.

Settings picked on AMI dev:

```
.venv/bin/python scripts/vad_sweep_dev.py            # S2a WebRTC VAD
.venv/bin/python scripts/vad_sweep_dev.py --silero   # S2b Silero VAD
M=ref/ami/dev.meetings.txt O=results/raw/ami_dev_full DS=ami_dev scripts/sweep_short_dev.sh cmn "1.0 1.1 1.2"   # S1 threshold
.venv/bin/python scripts/run_pyannote_style.py extract --wav-dir data/ami/audio --meetings-file ref/ami/dev.meetings.txt \
  --cache-dir results/cache/pyannote_style --timing-csv results/raw/ami_dev/pyannote_style_extract_timing.csv
.venv/bin/python scripts/sweep_pyannote_style_dev.py  # S3 clustering
```

AMI test:

```
scripts/run_ami_rerun.sh test spectral
scripts/run_ami_rerun.sh test 1.1
scripts/run_spectral_silero_test.sh
scripts/run_pyannote31_test.sh
scripts/run_community1.sh
# S3: extract once, then cluster with the dev-picked settings
.venv/bin/python scripts/run_pyannote_style.py extract --wav-dir data/ami/audio --meetings-file ref/ami/test.meetings.txt \
  --cache-dir results/cache/pyannote_style_test --timing-csv results/raw/ami/pyannote_style_extract_timing.csv
.venv/bin/python scripts/run_pyannote_style.py cluster --cache-dir results/cache/pyannote_style_test --meetings-file ref/ami/test.meetings.txt \
  --out-dir results/raw/ami/pyannote_style_rttm --threshold 0.7 --min-cluster-size 12 --min-clean-ratio 0.2
.venv/bin/python scripts/run_pyannote_style.py cluster --cache-dir results/cache/pyannote_style_test --meetings-file ref/ami/test.meetings.txt \
  --out-dir results/raw/ami/pyannote_style_oracle_rttm --threshold 0.7 --min-cluster-size 24 --min-clean-ratio 0.2 \
  --oracle-ref-dir ref/ami/only_words/rttms/test

scripts/score_ami_test.sh                                   # results/summary.csv
.venv/bin/python scripts/corpus_der.py > results/corpus_der_ami_test.txt
.venv/bin/python scripts/run_community1.py                   # results/summary_community1.csv
.venv/bin/python paper/make_tables.py                        # paper/tables/*.tex
```

Speed (one thread, no other benchmark job running, 3 AMI test meetings): `scripts/run_timing_idle.sh` and
`scripts/run_timing_community1.sh`. Each checks its RTTMs against the test run.

Real Nepali. DATASET is `indic_diarbench_ne` or `indicvoices_ne_calls`. GROUP is `sherpa`,
`spectral`, `silero`, `pyannote_style` or `pyannote31`.

```
scripts/real_nepali/run_real.sh DATASET GROUP
scripts/run_community1_nepali.sh DATASET
scripts/real_nepali/score_real.sh          # results/summary_nepali_real.csv, results/corpus_der_nepali_real.txt
.venv/bin/python scripts/real_nepali/report_real.py
```

Calls in the other languages. LANG is `hindi`, `bengali` or `maithili`:

```
U=https://iv-release.objectstore.e2enetworks.net/dmu_release
.venv/bin/python scripts/real_nepali/stream_indicvoices.py $U/v1_Hindi_train.tgz data/iv_other/hindi/raw_v1_train --max-gb 1.0
scripts/real_nepali/run_iv_other.sh LANG prep     # then cpu, pyannote31, community1, score
.venv/bin/python scripts/iv_languages.py          # results/iv_languages.csv
```

NepDiar-Sim. DATASET is `nepali_sim` (clean) or `nepali_sim_rn` (reverb + noise).

```
scripts/run_nepali_sim.sh DATASET GROUP     # or scripts/run_nepali_sim_all.sh for every group in three queues
scripts/run_community1_nepali.sh DATASET
scripts/score_nepali_sim.sh                 # results/summary_nepali_sim.csv, results/corpus_der_nepali_sim.txt
.venv/bin/python scripts/nepali_sim_report.py
```

English twin. DATASET is `english_sim` or `english_sim_rn`, GROUP as above plus `community1`.

```
scripts/run_english_sim.sh DATASET GROUP    # or scripts/run_english_sim_all.sh for everything
scripts/score_english_sim.sh                # results/summary_english_sim.csv, results/corpus_der_english_sim.txt
.venv/bin/python scripts/sim_pair_test.py   # results/sim_pair_test.csv, the paired Nepali minus English test
.venv/bin/python scripts/sim_twin_stats.py  # results/sim_twin_stats.csv, how close the two sets are
```

Most tables at once, from the released per-file scores and RTTMs, with no audio: `scripts/rebuild_tables.sh`.
It runs in the `.venv` built from `requirements.txt` as in Setup, and stops if that `.venv` is missing.
It took 21 seconds in our run and ends by checking every table against `paper/tables/SHA256SUMS`. It reruns
the statistics behind the twin, subset, reuse, IndicVoices paired, miss location and true-count tables, and
`scripts/real_nepali/sync_from_rttm.py` for `results/iv_sync.csv`. The chars, pausediag, simref and sexmix
tables come from their result files as shipped, because their scripts need the source audio. The revision
tables (`revtwin`, `reveer`) are rebuilt from `results/raw/rev_exp/`, which holds the RTTMs and scores of
the two revision twins and the per-trial scores of the verification check. `--rescore`
first rescores every set from the RTTMs; for the IndicVoices calls it needs the prep output above.

## Layout

System RTTMs are in `results/raw/<dataset>/<system>_rttm/`, with per-recording scores and run times
nearby. The tables are `results/summary*.csv` and `results/corpus_der_*.txt`. `paper/analysis/` has
the small scripts behind single numbers in the paper. S3's embedding caches (`results/cache/`) are
left out, the `extract` step rebuilds them.

## Licences

The code is under the GNU AGPL 3.0 (`LICENSE`). Data files carry their source's licence, listed
with citations in `DATA-LICENSES.txt`:

- AMI references and UEMs: CC BY 4.0 (the BUT repo is Apache 2.0,
  `ref/ami/LICENSE-AMI-diarization-setup`).
- Indic DiarBench references: CC BY 4.0.
- IndicVoices call references (`data/indicvoices_ne_calls/`, `data/iv_other/`): CC BY 4.0.
- NepDiar-Sim manifests, references and checksums: CC BY-SA 4.0 (derived from OpenSLR 54).
- English twin manifests, references and checksums, including the two revision twins in
  `data/english_sim_rev/`: CC BY-SA 4.0 (LibriSpeech is CC BY 4.0, the rooms, noise plan and timing
  are NepDiar-Sim's).
- System outputs and scores follow the licence of the set they were run on.

The audio is not redistributed. Get it from the sources above under their terms.
