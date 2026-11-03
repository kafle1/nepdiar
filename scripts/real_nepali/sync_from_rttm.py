#!/usr/bin/env python3
"""IndicVoices calls: the reference-mask part of the A-to-B sync check of sync_tight_iv.py, rebuilt from the
released reference RTTMs and manifest.csv alone, so no audio is needed. Same frames (25 ms, 10 ms hop) and the
same +-2 s lag scan; the frame count comes from duration_s in the manifest. The waveform and energy columns of
the original sync.csv need the gated audio and are left out.
Writes results/iv_sync.csv and prints the numbers the paper quotes (median best lag, median lag-0 gap, and the
calls whose overlap share drops by more than 0.05 away from lag 0)."""
import csv
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
D = R / "data/indicvoices_ne_calls"
HOP, WIN, SR, MAXLAG = 0.010, 0.025, 8000, 200


def mask_from(segs, n):
    t = np.arange(n) * HOP + WIN / 2
    m = np.zeros(n, bool)
    for a, b in segs:
        m |= (t >= a) & (t < b)
    return m


def lag_overlap(a, b):
    """overlap of a with b shifted by k frames, over the smaller side's speech, for k in -MAXLAG..MAXLAG"""
    ks, n = np.arange(-MAXLAG, MAXLAG + 1), len(a)
    o = [(a[k:] & b[:n - k]).sum() if k >= 0 else (a[:n + k] & b[-k:]).sum() for k in ks]
    return ks * HOP, np.array(o) / max(1, min(a.sum(), b.sum()))


rows = []
for r in csv.DictReader(open(D / "manifest.csv")):
    u = r["call_id"]
    ref = {}
    for line in open(D / "rttm" / f"{u}.rttm"):
        f = line.split()
        ref.setdefault(f[7], []).append((float(f[3]), float(f[3]) + float(f[4])))
    assert set(ref) == {"A", "B"}, (u, set(ref))
    n = 1 + (round(float(r["duration_s"]) * SR) - int(WIN * SR)) // int(HOP * SR)
    lg, o = lag_overlap(mask_from(ref["A"], n), mask_from(ref["B"], n))
    rows.append({"uri": u, "ref_ovl_lag0": round(float(o[MAXLAG]), 4), "ref_ovl_min": round(float(o.min()), 4),
                 "ref_best_lag_s": round(float(lg[o.argmin()]), 2)})
with open(R / "results/iv_sync.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
bl = np.array([r["ref_best_lag_s"] for r in rows])
gap = np.array([r["ref_ovl_lag0"] - r["ref_ovl_min"] for r in rows])
print(f"{len(rows)} calls; best lag median {np.median(bl):.2f} s; lag-0 overlap above its minimum, median {np.median(gap):.4f}")
print("gap > 0.05:", sorted((r["uri"], r["ref_best_lag_s"]) for r, g in zip(rows, gap) if g > 0.05))
