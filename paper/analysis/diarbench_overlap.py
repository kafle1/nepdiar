"""Overlap of the 25 Indic DiarBench Nepali clips under two definitions, to set our figure
next to the 22.9% that the Indic DiarBench paper gives for Nepali ("averaged over all conditions", basis unstated).

Reads data/nepali_real/diarbench/stats.csv of the release (overlapped and speech seconds per clip, from our
merged references): pooled share = sum(overlap) / sum(speech), clip mean = mean of per-clip overlap / speech.
Run from the repo root: python3 paper/analysis/diarbench_overlap.py
Writes paper/analysis/diarbench_overlap.csv.
"""
import csv
import os
from pathlib import Path

R = Path(__file__).resolve().parents[2]
rows = list(csv.DictReader(open(Path(os.environ.get("NEPDIAR_DATA", R)) / "data/nepali_real/diarbench/stats.csv")))
o = [float(r["overlap_s"]) for r in rows]
s = [float(r["speech_s"]) for r in rows]
out = {"clips": len(rows), "pooled_overlap_pct_of_speech": round(100 * sum(o) / sum(s), 1),
       "clip_mean_overlap_pct_of_speech": round(100 * sum(a / b for a, b in zip(o, s)) / len(rows), 1)}
with open(Path(__file__).with_suffix(".csv"), "w", newline="") as f:
    w = csv.DictWriter(f, list(out))
    w.writeheader()
    w.writerow(out)
print(out)
