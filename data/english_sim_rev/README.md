# Two more English twins (added at revision)

Two rebuilds of the English twin for the exploratory checks added at revision. Both keep the NepDiar-Sim
plans, rooms, noise and SNRs and change only the English speaker pool. `make_english_sim.py` runs unchanged;
`scripts/rev_twin.py` only points it at another set of LibriSpeech subsets.

- `distinct/`: no LibriSpeech speaker is used more than once. The pool is dev-clean and test-clean plus
  15 female and 15 male train-clean-100 speakers drawn in a seeded order (`speakers_added.tsv`, column
  `taken`). 90 speakers fill the 90 slots, 29 of them from train-clean-100.
- `other/`: the same rule on dev-other, test-other and 15 + 15 train-other-500 speakers. 90 of the 96
  candidates are used, none twice.

Each folder has the same files as `data/english_sim/release/`: conversation lists, `rttm/`, `uem/`,
`placement.tsv`, `manifest_rn.tsv`, `rirs.npz`, `librispeech_utterances.tsv`, `turn_stats.json`,
`sources.sha256` (every source file fetched) and `wav_sha256/` (every rendered WAV). No audio is shipped.

## Rebuild

The sources were read from the Hugging Face parquet copy of LibriSpeech (`openslr/librispeech_asr`,
revision 71cacbfb7e2354c4226d01e70d77d5fca3d04ba1). `rev_fetch.py` reads only the row groups that hold the
wanted speakers and writes the files in the OpenSLR layout; the OpenSLR 12 tarballs give the same files.
DEMAND is the same as for the first twin. From the repo root, with the `.venv` of the README:

```
H=https://huggingface.co/datasets/openslr/librispeech_asr/resolve/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/all
L=data/librispeech_rev
awk 'NR > 1 && $4 == 1 {print $1}' data/english_sim_rev/distinct/speakers_added.tsv > $L.distinct.txt
awk 'NR > 1 && $4 == 1 {print $1}' data/english_sim_rev/other/speakers_added.tsv > $L.other.txt
.venv/bin/python scripts/rev_fetch.py parquet $H/validation.clean/0000.parquet --dest $L --subset dev-clean
.venv/bin/python scripts/rev_fetch.py parquet $H/test.clean/0000.parquet --dest $L --subset test-clean
.venv/bin/python scripts/rev_fetch.py parquet $(seq -f "$H/train.clean.100/%04g.parquet" 0 13) --dest $L --subset train-clean-100 --speakers-file $L.distinct.txt
.venv/bin/python scripts/rev_fetch.py parquet $H/validation.other/0000.parquet --dest $L --subset dev-other
.venv/bin/python scripts/rev_fetch.py parquet $H/test.other/0000.parquet --dest $L --subset test-other
.venv/bin/python scripts/rev_fetch.py parquet $(seq -f "$H/train.other.500/%04g.parquet" 0 63) --dest $L --subset train-other-500 --speakers-file $L.other.txt
for s in distinct:dev-clean,test-clean,train-clean-100 other:dev-other,test-other,train-other-500; do
  A="--subsets ${s#*:} --libri $L --out data/english_sim_rev/${s%%:*} --nep data/nepali_sim/release"
  .venv/bin/python scripts/rev_twin.py render_clean $A
  .venv/bin/python scripts/rev_twin.py render_rn $A --demand-zips data/demand/zips
done
```

Run the six systems and score them (`.` is the folder that holds the three `.venv*`), then the paired tests as in
`scripts/rebuild_tables.sh`:

```
for g in sherpa spectral silero pyannote_style pyannote31 community1; do
  scripts/rev_run_sims.sh engdistinct_sim data/english_sim_rev/distinct wav $g . results/cache  # also engdistinct_sim_rn with wav_rn, and engother_sim(_rn) with other/
done
scripts/rev_score.sh engdistinct_sim data/english_sim_rev/distinct .venv/bin/python
```

The verification check (E2) needs the OpenSLR 54 zips of the NepDiar-Sim rebuild unzipped into `data/slr54/audio`:

```
E=results/raw/rev_exp/e2
.venv/bin/python scripts/rev_eer.py select $E data/english_sim_rev/distinct/conversations.tsv
.venv/bin/python scripts/rev_eer.py crops $E --nep-audio data/slr54/audio --libri $L --lo 1.0 --hi 2.0
for m in onnx sherpa; do .venv/bin/python scripts/rev_eer.py embed $E --model $m; done
.venv-pyannote3/bin/python scripts/rev_eer.py embed $E --model pyannote31 && .venv-pyannote/bin/python scripts/rev_eer.py embed $E --model community1
.venv/bin/python scripts/rev_eer.py trials $E && .venv/bin/python scripts/rev_eer.py score $E/trials.csv
```

Only `trials.csv` and the speaker lists ship; the embeddings stay on the machine that made them.

`rev_fetch.py` needs pyarrow (`pip install pyarrow`). Compare `$L/SHA256SUMS` with `sources.sha256` and each
`wav/SHA256SUMS` and `wav_rn/SHA256SUMS` with `wav_sha256/`. The same caveat as for the first twin holds:
another machine or library build may change the last bits of some WAVs. `prep` and `plan` remake the
manifests and need `LibriSpeech/SPEAKERS.TXT` in `$L`.

## Licence

As for the first twin: these files are CC BY-SA 4.0, since they reuse NepDiar-Sim's rooms, noise plan and
timing. LibriSpeech is CC BY 4.0 (Panayotov et al., ICASSP 2015), DEMAND is CC BY 4.0 (Zenodo 1227121).
