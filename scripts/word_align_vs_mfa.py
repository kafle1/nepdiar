#!/usr/bin/env python3
"""How far align_words.py's English word edges sit from the published Montreal Forced Aligner alignments of the
same LibriSpeech recordings (Lugosch et al., 2019, doi 10.5281/zenodo.2619474), and how the two compare once gaps
under 300 ms are bridged. Writes results/word_align_vs_mfa.csv."""
import csv
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT
from twin_word_ref import pieces, words

ours = words("english")
starts, ends, skipped, n_rec, both, only_ours, only_mfa = [], [], [], 0, 0, 0, 0
with zipfile.ZipFile(ROOT / "data/mfa/librispeech_alignments.zip") as z:
    for n in z.namelist():
        uid = Path(n).stem
        if uid not in ours:
            continue
        tier = z.read(n).decode().split('name = "words"')[1].split("item [")[0]
        iv = [(round(1000 * float(a)), round(1000 * float(b)), t)
              for a, b, t in re.findall(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "([^"]*)"', tier)]
        e = [iv[-1][1]]
        mfa = [{"start_ms": a, "end_ms": b} for a, b, t in iv if t]
        if len(mfa) != len(ours[uid]):
            skipped.append(uid)
            continue
        n_rec += 1
        starts += [int(o["start_ms"]) - m["start_ms"] for o, m in zip(ours[uid], mfa)]
        ends += [int(o["end_ms"]) - m["end_ms"] for o, m in zip(ours[uid], mfa)]
        on = []
        for ws in (ours[uid], mfa):
            v = np.zeros(e[-1] // 10 + 100, bool)
            for a, b in pieces(ws, 300, 0):
                v[a // 10:b // 10] = True
            on.append(v)
        both += int((on[0] & on[1]).sum())
        only_ours += int((on[0] & ~on[1]).sum())
        only_mfa += int((~on[0] & on[1]).sum())
row = {"recordings": n_rec, "word_count_differs": len(skipped), "not_in_mfa": len(ours) - n_rec - len(skipped), "words": len(starts)}
for k, v in (("start", np.array(starts)), ("end", np.array(ends))):
    row.update({f"{k}_median_ms": float(np.median(v)), f"{k}_median_abs_ms": float(np.median(abs(v))), f"{k}_p90_abs_ms": float(np.percentile(abs(v), 90))})
row.update({"speech_here_over_mfa": round((both + only_ours) / (both + only_mfa), 4),
            "mfa_speech_missed_here": round(only_mfa / (both + only_mfa), 4), "here_not_in_mfa": round(only_ours / (both + only_mfa), 4)})
with open(ROOT / "results/word_align_vs_mfa.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(row))
    w.writeheader()
    w.writerow(row)
print(row)
