#!/usr/bin/env python3
"""Added check (ANALYSIS_PLAN.md addendum, 2026-12-07): IndicVoices calls in Hindi, Bengali and Maithili beside
the Nepali calls. Per language, configuration and reference (transcript segments, tight): pooled DER, miss, false
alarm and confusion with no collar, with a 95% percentile CI for pooled DER from 10,000 bootstrap resamples of
calls (default_rng(0)), and calls whose output has 2 speakers. Per language and reference: calls, hours, reference
speech, overlap share, and the share of transcript-reference speech the tight rule removes. Nepali is shown with
all 92 calls and with the first 30 of its own speaker-disjoint walk (calls.txt order). Descriptive only.
Error time = rate x the call's reference speech, which comes from the reference RTTM and UEM as pyannote.metrics
counts it. A missing scores file or call stops the script. Writes results/iv_languages.csv."""
import csv
import sys
from pathlib import Path

import numpy as np
from pyannote.metrics.diarization import DiarizationErrorRate

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT
from score import load_annotation, load_uem

SYSTEMS = ["pyannote31", "pyannote_style", "sherpa_onnx", "wespeaker_spectral", "wespeaker_spectral_silero", "community1"]
N_BOOT = 10000
NE = ROOT / "data/indicvoices_ne_calls"
NE_CALLS = (ROOT / "data/nepali_real/indicvoices/calls.txt").read_text().split()
SETS = [("nepali", "Nepali", NE, NE_CALLS, lambda s, t: ROOT / "results/raw" / f"scores_{s}_indicvoices_ne_calls{t}.csv"),
        ("nepali_first30", "Nepali, first 30", NE, NE_CALLS[:30], lambda s, t: ROOT / "results/raw" / f"scores_{s}_indicvoices_ne_calls{t}.csv")]
for lang in ("hindi", "bengali", "maithili"):
    d = ROOT / "data/iv_other" / lang
    if (d / "calls.txt").exists():
        SETS.append((lang, lang.capitalize(), d, (d / "calls.txt").read_text().split(),
                     lambda s, t, lang=lang: ROOT / "results/raw/rev_exp" / f"iv_{lang}" / f"scores_{s}{t}.csv"))


def speech_overlap(rttm, uri, dur):
    """reference speech and overlap seconds on a 10 ms grid, as prep_indicvoices.py counts them"""
    n = int(dur / 0.01) + 1
    m = {}
    for line in open(rttm):
        f = line.split()
        a, b = float(f[3]), float(f[3]) + float(f[4])
        m.setdefault(f[7], np.zeros(n, bool))[int(a / 0.01):int(b / 0.01)] = True
    v = list(m.values()) + [np.zeros(n, bool)] * 2  # a side the tight rule empties counts as silent
    anyv, both = v[0] | v[1], v[0] & v[1]
    return anyv.sum() * 0.01, both.sum() * 0.01


rows = []
for key, name, d, calls, scores in SETS:
    if len(set(calls)) != len(calls):
        raise SystemExit(f"{key}: repeated call ids")
    durs = {u: float(open(d / "uem" / f"{u}.uem").read().split()[3]) for u in calls}
    so = {r: [speech_overlap(d / r / f"{u}.rttm", u, durs[u]) for u in calls] for r in ("rttm", "rttm_tight")}
    for ref, sfx in (("rttm", ""), ("rttm_tight", "_tight")):
        m = DiarizationErrorRate(collar=0.0, skip_overlap=False)
        tot = np.array([m(r := load_annotation(d / ref / f"{u}.rttm", u), r, uem=load_uem(d / "uem" / f"{u}.uem", u),
                          detailed=True)["total"] for u in calls])
        sp = sum(a for a, _ in so[ref])
        base = {"set": key, "language": name, "reference": "transcript" if ref == "rttm" else "tight", "n_calls": len(calls),
                "hours": round(sum(durs.values()) / 3600, 3), "speech_h": round(sp / 3600, 3),
                "overlap_share": round(sum(b for _, b in so[ref]) / sp, 4),
                "tight_removes_share": round(1 - sum(a for a, _ in so["rttm_tight"]) / sum(a for a, _ in so["rttm"]), 4)}
        idx = np.random.default_rng(0).integers(0, len(calls), size=(N_BOOT, len(calls)))
        for s in SYSTEMS:
            p = scores(s, sfx)
            got = {r["uri"]: r for r in csv.DictReader(open(p))}
            missing = [u for u in calls if u not in got]
            if missing:
                raise SystemExit(f"{p}: {len(missing)} calls missing, e.g. {missing[0]}")
            e = {k: np.array([float(got[u][f"{k}_no_collar"]) for u in calls]) * tot for k in ("der", "miss", "fa", "conf")}
            b = 100 * e["der"][idx].sum(1) / tot[idx].sum(1)
            lo, hi = np.percentile(b, [2.5, 97.5])
            rows.append({**base, "system": s,
                         **{f"pooled_{k}": f"{100 * e[k].sum() / tot.sum():.2f}" for k in e},
                         "der_ci95_lo": f"{lo:.2f}", "der_ci95_hi": f"{hi:.2f}",
                         "k_right": sum(int(got[u]["hyp_speakers"]) == 2 for u in calls)})
with open(ROOT / "results/iv_languages.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r["set"], r["reference"], r["system"], r["pooled_der"], r["pooled_miss"], r["pooled_fa"], r["pooled_conf"],
          f"[{r['der_ci95_lo']}, {r['der_ci95_hi']}]", r["k_right"], r["tight_removes_share"], r["overlap_share"])
