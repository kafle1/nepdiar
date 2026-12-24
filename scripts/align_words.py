#!/usr/bin/env python3
"""Word times for every source recording in the twin, one aligner for both languages (ANALYSIS_PLAN.md
addendum of 2026-12-24). Writes results/word_align/<lang>.tsv: file_id, word, start_ms, end_ms, score, wildcard.
A finished recording is skipped, so a cut run can be started again. CPU only: on the Apple GPU the memory in use
grows with every new recording length.
  .venv-pyannote3/bin/python scripts/align_words.py nepali|english"""
import csv
import io
import re
import sys
import zipfile
from pathlib import Path

import soundfile as sf
import torch
import uroman
from torchaudio.pipelines import MMS_FA

ROOT = Path(__file__).resolve().parents[1]
SR = 16000
lang = sys.argv[1]


def read_tsv(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


if lang == "nepali":
    ids = sorted({r["slr54_file_id"] for r in read_tsv(ROOT / "data/nepali_sim/placement.tsv")})
    text = {a[0]: a[2] for a in (ln.rstrip("\n").split("\t") for ln in open(ROOT / "data/slr54/utt_spk_text.tsv", encoding="utf-8"))}
    where = {Path(n).stem: (z, n) for z in map(zipfile.ZipFile, sorted((ROOT / "data/slr54/zips").glob("*.zip")))
             for n in z.namelist() if n.endswith(".flac")}
    audio = lambda i: io.BytesIO(where[i][0].read(where[i][1]))
else:
    ids = sorted({r["librispeech_id"] for r in read_tsv(ROOT / "data/english_sim/placement.tsv")})
    libri = ROOT / "data/librispeech/LibriSpeech"
    text = {a: b for t in libri.rglob("*.trans.txt") for a, b in (ln.rstrip("\n").split(" ", 1) for ln in open(t))}
    where = {p.stem: p for p in libri.rglob("*.flac")}
    audio = lambda i: where[i]

rom = uroman.Uroman()
code = {"nepali": "npi", "english": "eng"}[lang]


def spell(word):
    s = re.sub("[^a-z']", "", rom.romanize_string(word, lcode=code).lower())
    return "*" if any(c.isdigit() for c in word) or not s.strip("'") else s


out = ROOT / "results/word_align" / f"{lang}.tsv"
out.parent.mkdir(exist_ok=True)
rows = {}
for r in read_tsv(out) if out.exists() else []:
    rows.setdefault(r["file_id"], []).append(r)
# a cut run can leave its last recording half written
done = {i: v for i, v in rows.items() if v[0]["word"] == "-1" or len(v) == len(text[i].split())}
print(len(done), "kept,", len(rows) - len(done), "half written")
torch.set_num_threads(4)
model = MMS_FA.get_model().eval()
tok, align = MMS_FA.get_tokenizer(), MMS_FA.get_aligner()


def word_times(x, words):
    with torch.inference_mode():
        em = model(torch.from_numpy(x)[None])[0][0]
    ms = len(x) / len(em) / 16
    return [(round(s[0].start * ms), round(s[-1].end * ms), sum(c.score * len(c) for c in s) / sum(len(c) for c in s))
            for s in align(em, tok(words))]


def load(i):
    x, sr = sf.read(audio(i), dtype="float32", always_2d=True)
    assert sr == SR, (i, sr)
    return x[:, 0], [spell(t) for t in text[i].split()]


with open(out, "w", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["file_id", "word", "start_ms", "end_ms", "score", "wildcard"])
    w.writerows(r.values() for v in done.values() for r in v)
    f.flush()
    for n, i in enumerate(x for x in ids if x not in done):
        x, words = load(i)
        try:
            times = word_times(x, words)
        except RuntimeError as e:  # more letters than frames
            print("NOT ALIGNED", i, e, flush=True)
            w.writerow([i, -1, "", "", "", ""])
            continue
        w.writerows([i, k, a, b, f"{c:.4f}", int(t == "*")] for k, (t, (a, b, c)) in enumerate(zip(words, times)))
        if n % 100 == 0:
            f.flush()
            print(n, "done of", len(ids) - len(done), flush=True)
print("ALL ALIGNED", lang)
