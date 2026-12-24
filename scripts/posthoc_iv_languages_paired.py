#!/usr/bin/env python3
"""Exploratory, added after the results of iv_languages.py: S2b, the cascade that cannot output overlapped speech, against
S3, S4 and S5 on each language's calls, under both references. Difference in pooled DER (S2b minus the other, no collar,
points) with a 95% percentile interval from 10,000 bootstrap resamples of calls, default_rng(0), unadjusted. Nepali is
shown with all 92 calls and with the first 30 of its walk. Writes results/posthoc_iv_languages_paired.csv."""
import contextlib
import csv
import io

import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    from iv_languages import DiarizationErrorRate, ROOT, SETS, load_annotation, load_uem

OTHER = {"pyannote_style": "S3", "pyannote31": "S4", "community1": "S5"}
rows = []
for key, name, d, calls, scores in SETS:
    idx = np.random.default_rng(0).integers(0, len(calls), (10000, len(calls)))
    for ref, sfx in (("rttm", ""), ("rttm_tight", "_tight")):
        m = DiarizationErrorRate(collar=0.0, skip_overlap=False)
        tot = np.array([m(r := load_annotation(d / ref / f"{u}.rttm", u), r, uem=load_uem(d / "uem" / f"{u}.uem", u), detailed=True)["total"]
                        for u in calls])

        def err(s):
            with open(scores(s, sfx), newline="") as f:
                got = {r["uri"]: float(r["der_no_collar"]) for r in csv.DictReader(f)}
            return np.array([got[u] for u in calls]) * tot

        base = err("wespeaker_spectral_silero")
        for s, short in OTHER.items():
            d_ = base - err(s)
            lo, hi = np.percentile(100 * d_[idx].sum(1) / tot[idx].sum(1), [2.5, 97.5])
            rows.append({"set": key, "language": name, "reference": "transcript" if ref == "rttm" else "tight", "n_calls": len(calls),
                         "against": short, "diff": f"{100 * d_.sum() / tot.sum():.2f}", "lo": f"{lo:.2f}", "hi": f"{hi:.2f}"})
with open(ROOT / "results/posthoc_iv_languages_paired.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(*r.values())
