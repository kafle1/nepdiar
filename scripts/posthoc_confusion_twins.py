#!/usr/bin/env python3
"""Exploratory, added after the results: does the confusion gap depend on which English speakers the twin uses, or on
the mix of men and women? Per-conversation confusion (no collar, estimated speaker count, released references) on
NepDiar-Sim minus that on the original twin, on the twin with 90 different English speakers, on the twin from
LibriSpeech's "other" parts, and on the mean of the three; over all 30 conversations and over the 17 whose sex mix
matches (sim_sex_mix.py). The row S4-S5 is the paired difference of the two gaps: the same segmentation and embeddings
with another clustering step. "word" is the gap on the original twin against the word-aligned references
(twin_word_ref_conversations.csv). Paired percentile bootstrap, 10,000 resamples, default_rng(0). Also how many conversations
came out with too few speakers. Writes results/posthoc_confusion_twins.csv."""
import csv

import numpy as np

from common import ROOT

SYSTEMS = {"pyannote31": "S4", "pyannote_style": "S3", "sherpa_onnx": "S1", "wespeaker_spectral": "S2a",
           "wespeaker_spectral_silero": "S2b", "community1": "S5"}
RAW = ROOT / "results/raw"


def load(p):
    with open(p, newline="") as f:
        return {r["uri"].split("_", 1)[1]: r for r in csv.DictReader(f)}


matched = {r["uri"].split("_", 1)[1] for r in csv.DictReader(open(ROOT / "results/sim_sex_mix_conversations.csv")) if r["match"] == "exact"}
word = {}
for r in csv.DictReader(open(ROOT / "results/twin_word_ref_conversations.csv")):
    if r["view"] == "word_300":
        word[r["condition"], r["system"], r["lang"], r["conversation"]] = 100 * float(r["conf"]) / float(r["speech"])
rows, kept = [], {}


def add(cond, short, subset, gaps, extra):
    row = {"condition": cond, "system": short, "subset": subset, "n": len(gaps["original"])}
    idx = np.random.default_rng(0).integers(0, row["n"], (10000, row["n"]))
    for t, d in gaps.items():
        lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
        row.update({f"{t}_d": f"{d.mean():.2f}", f"{t}_lo": f"{lo:.2f}", f"{t}_hi": f"{hi:.2f}"})
    rows.append({**row, **extra})


for cond, rn in (("clean", ""), ("reverb_noise", "_rn")):
    for s, short in SYSTEMS.items():
        ne = load(RAW / f"scores_{s}_nepali_sim{rn}.csv")
        en = {"original": load(RAW / f"scores_{s}_english_sim{rn}.csv"),
              **{t: load(RAW / f"rev_exp/scores_{s}_eng{t}_sim{rn}.csv") for t in ("distinct", "other")}}
        assert all(set(e) == set(ne) and len(ne) == 30 for e in en.values())
        few = lambda t: sum(int(r["hyp_speakers"]) < int(r["ref_speakers"]) for r in t.values())
        for subset, keys in (("all", sorted(ne)), ("same sex mix", sorted(matched))):
            c = lambda t: np.array([100 * float(t[u]["conf_no_collar"]) for u in keys])
            gaps = {t: c(ne) - c(e) for t, e in en.items()}
            gaps["mean of three"] = np.mean(list(gaps.values()), axis=0)
            gaps["word"] = np.array([word[cond, short, "nepali", u] - word[cond, short, "english", u] for u in keys])
            kept[cond, short, subset] = gaps
            add(cond, short, subset, gaps, {"too_few_nepali": few(ne), **{f"too_few_{t}": few(e) for t, e in en.items()}})
    for subset in ("all", "same sex mix"):
        x, y = kept[cond, "S4", subset], kept[cond, "S5", subset]
        add(cond, "S4-S5", subset, {t: x[t] - y[t] for t in x}, {})
with open(ROOT / "results/posthoc_confusion_twins.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]), restval="")
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(*r.values())
