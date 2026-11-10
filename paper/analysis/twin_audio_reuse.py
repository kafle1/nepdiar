"""How much English source audio the twin repeats across conversations.

Reads data/english_sim/placement.tsv of the release and counts LibriSpeech utterances, and exact regions
(utterance, start, end), placed in more than one conversation, with the number of placed segments they fill.
Run from the repo root: python3 paper/analysis/twin_audio_reuse.py
Writes paper/analysis/twin_audio_reuse.csv.
"""
import csv
import os
from collections import defaultdict
from pathlib import Path

R = Path(__file__).resolve().parents[2]
rows = list(csv.DictReader(open(Path(os.environ.get("NEPDIAR_DATA", R)) / "data/english_sim/placement.tsv"), delimiter="\t"))
utt, reg = defaultdict(set), defaultdict(set)
for r in rows:
    utt[r["librispeech_id"]].add(r["uri"])
    reg[(r["librispeech_id"], r["src_start_ms"], r["src_end_ms"])].add(r["uri"])
multi_utt = {u for u, c in utt.items() if len(c) > 1}
multi_reg = {k for k, c in reg.items() if len(c) > 1}
out = {"placed_segments": len(rows), "utterances_used": len(utt), "utterances_in_two_or_more_conversations": len(multi_utt),
       "regions_in_two_or_more_conversations": len(multi_reg),
       "segments_from_repeated_regions": sum(1 for r in rows if (r["librispeech_id"], r["src_start_ms"], r["src_end_ms"]) in multi_reg)}
with open(Path(__file__).with_suffix(".csv"), "w", newline="") as f:
    w = csv.DictWriter(f, list(out))
    w.writeheader()
    w.writerow(out)
print(out)
