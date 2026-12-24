#!/usr/bin/env python3
"""A second look at the word-aligned references, by a speech detector that saw neither the transcript nor the energy
trim: Silero VAD at its released threshold of 0.5, no padding, on every 5th source recording of each language.
Inside the energy trim it asks how much of what the word alignment keeps, and of what it leaves out, sounds like
speech to the detector, and how much of the speech left out lies within 150 ms of a word's start or end. It also
listens to every placed piece that holds no aligned word.
Added after the plan. Writes results/word_align_vs_vad.csv.  .venv/bin/python scripts/word_align_vs_vad.py"""
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT
import make_english_sim as eng
import make_nepali_sim as nep
from check_nepali_speakers import trim
from twin_word_ref import ID, pieces, words

N = 512  # samples per detector step, 32 ms


def detect(sess, x):
    h = c = np.zeros((2, 1, 64), np.float32)
    out = np.zeros(len(x) // N, bool)
    for i in range(len(out)):
        p, h, c = sess.run(None, {"x": x[None, i * N:(i + 1) * N], "h": h, "c": c})
        out[i] = p[0, 0] > 0.5
    return out


def mask(spans, n):
    t = (np.arange(n) + 0.5) * N / 16  # ms at each step's centre
    m = np.zeros(n, bool)
    for a, b in spans:
        m |= (t >= a) & (t < b)
    return m


def run(job):
    lang, part = job
    o = ort.SessionOptions()
    o.intra_op_num_threads = o.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ROOT / "models/silero/silero_vad.onnx"), sess_options=o, providers=["CPUExecutionProvider"])
    reader = nep.ZipAudio(nep.SLR / "zips") if lang == "nepali" else eng.LibriAudio(ROOT / "data/librispeech")
    W, tot = words(lang), np.zeros(7)
    for i in sorted(W)[::5][part::2]:
        if W[i][0]["word"] == "-1":
            continue
        x = np.asarray(reader.read(i), np.float32)
        v = detect(sess, x)
        n = len(v)
        kept, word, near = mask(trim(x), n), mask(pieces(W[i], 300, 0), n), mask(pieces(W[i], 300, 150), n)
        left = kept & ~word
        tot += [1, kept.sum(), (kept & word).sum(), (kept & word & v).sum(), left.sum(), (left & v).sum(), (left & v & near).sum()]
    return tot


def wordless(lang):
    """placed pieces with no aligned word: how many, how many without one step heard as speech, share of steps heard"""
    o = ort.SessionOptions()
    o.intra_op_num_threads = o.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ROOT / "models/silero/silero_vad.onnx"), sess_options=o, providers=["CPUExecutionProvider"])
    reader = nep.ZipAudio(nep.SLR / "zips") if lang == "nepali" else eng.LibriAudio(ROOT / "data/librispeech")
    W, heard = words(lang), []
    for r in nep.read_tsv(ROOT / "data" / f"{lang}_sim" / "placement.tsv"):
        i, a, b = r[ID[lang]], int(r["src_start_ms"]), int(r["src_end_ms"])
        if any(int(w["end_ms"]) > a and int(w["start_ms"]) < b for w in W[i]):
            continue
        v = detect(sess, np.asarray(reader.read(i), np.float32))
        m = mask([(a, b)], len(v))
        heard.append((v & m).sum() / m.sum())
    return {"wordless_pieces": len(heard), "wordless_with_no_speech_heard": sum(h == 0 for h in heard),
            "wordless_share_heard": round(float(np.mean(heard)), 4)}


if __name__ == "__main__":
    rows = []
    with Pool(4) as p:
        got = p.map(run, [(l, k) for l in ("nepali", "english") for k in (0, 1)])
        none = p.map(wordless, ("nepali", "english"))
    for k, lang in enumerate(("nepali", "english")):
        rec, kept, word, word_v, left, left_v, left_near = got[2 * k] + got[2 * k + 1]
        rows.append({"lang": lang, "recordings": int(rec), "trim_min": round(kept * N / 16 / 6e4, 2),
                     "word_share_of_trim": round(word / kept, 4), "trim_heard_as_speech": round((word_v + left_v) / kept, 4), "word_heard_as_speech": round(word_v / word, 4),
                     "left_out_heard_as_speech": round(left_v / left, 4), "speech_left_out_share_of_trim": round(left_v / kept, 4),
                     "of_that_within_150ms_of_a_word": round(left_near / left_v, 4), **none[k]})
        print(rows[-1])
    with open(ROOT / "results/word_align_vs_vad.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
