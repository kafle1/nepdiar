#!/usr/bin/env python3
"""Exploratory, added at revision, not in the analysis plan: the paired Nepali minus English gap with the
reuse of English speakers built into the uncertainty, as a check on the primary test of sim_pair_test.py.
Per configuration, condition, component (der, conf; no collar, from the score CSVs) and subset (all 30,
and the 17 conversations whose sex mix matches exactly):
- two-way bootstrap: English speaker groups (union-find over shared LibriSpeech speakers) and Nepali speaker
  sets crossed, each replicate reweights conversation i by (draws of its English group) x (draws of its
  Nepali set) (Owen 2007, pigeonhole bootstrap). No Nepali speaker is in two conversations, so a Nepali set
  is one conversation. 10,000 replicates, default_rng(0) per test; percentile 95% CI; two-sided p as in the
  primary test; Holm across the 6 configurations within condition, component and subset.
- mixed model: d_i = mu + mean of u_s over the English speakers s of conversation i + e_i, REML; the Nepali
  set effect is not separable from e_i. Wald 95% CI and p for mu, Holm as above.
Groups are recomputed inside each subset. Values are DER points. Writes results/posthoc_twin_clustered.csv.
Usage: posthoc_twin_clustered.py [DATA_DIR], DATA_DIR holding nepali_sim/ and english_sim/ (default ROOT/data)."""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data"
SYSTEMS = ["sherpa_onnx", "wespeaker_spectral", "wespeaker_spectral_silero", "pyannote_style", "pyannote31", "community1"]
LABEL = {"sherpa_onnx": "S1", "wespeaker_spectral": "S2a", "wespeaker_spectral_silero": "S2b",
         "pyannote_style": "S3", "pyannote31": "S4", "community1": "S5"}
CONDITIONS = {"clean": ("nepali_sim", "english_sim"), "reverb_noise": ("nepali_sim_rn", "english_sim_rn")}
COMPONENTS = ("der", "conf")
N_BOOT = 10000
BOUND = 2.0


def reading(lo, hi):
    if -BOUND < lo and hi < BOUND:
        return "inside"
    if hi <= -BOUND or lo >= BOUND:
        return "outside"
    return "crosses"


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def groups_of(spk_lists):
    """union-find: conversations linked by any shared speaker get one group index"""
    parent = list(range(len(spk_lists)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    first = {}
    for i, spks in enumerate(spk_lists):
        for s in spks:
            if s in first:
                parent[find(i)] = find(first[s])
            else:
                first[s] = i
    roots = sorted({find(i) for i in range(len(spk_lists))})
    return np.array([roots.index(find(i)) for i in range(len(spk_lists))])


def twoway_boot(d, ge, gn):
    rng = np.random.default_rng(0)
    means, redrawn = np.empty(N_BOOT), 0
    b = 0
    while b < N_BOOT:
        ce = np.bincount(rng.integers(0, ge.max() + 1, ge.max() + 1), minlength=ge.max() + 1)
        cn = np.bincount(rng.integers(0, gn.max() + 1, gn.max() + 1), minlength=gn.max() + 1)
        w = ce[ge] * cn[gn]
        if w.sum() == 0:  # every drawn English group lost all its conversations in the Nepali draw
            redrawn += 1
            continue
        means[b] = (w * d).sum() / w.sum()
        b += 1
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = min(1.0, 2 * min(np.mean(means <= 0), np.mean(means >= 0)))
    return lo, hi, p, redrawn


def mixed(d, eng_lists):
    spk = sorted({s for spks in eng_lists for s in spks})
    z = np.zeros((len(d), len(spk)))
    for i, spks in enumerate(eng_lists):
        for s in spks:
            z[i, spk.index(s)] = 1.0 / len(spks)
    zz, n = z @ z.T, len(d)

    def fit(lam):  # REML with the residual variance profiled out; lam = speaker variance / residual variance
        hi = np.linalg.inv(lam * zz + np.eye(n))
        xhx = hi.sum()
        mu = hi.sum(axis=0) @ d / xhx
        r = d - mu
        s2 = r @ hi @ r / (n - 1)
        nll = 0.5 * (np.linalg.slogdet(lam * zz + np.eye(n))[1] + np.log(xhx) + (n - 1) * np.log(s2))
        return nll, mu, s2, xhx
    grid = np.concatenate([[0.0], np.logspace(-4, 4, 801)])
    k = int(np.argmin([fit(g)[0] for g in grid]))
    lam = grid[k]
    if 1 < k < len(grid) - 1:  # refine between the neighbouring grid points
        t = minimize_scalar(lambda t: fit(np.exp(t))[0], bounds=(np.log(grid[k - 1]), np.log(grid[k + 1])), method="bounded").x
        lam = float(np.exp(t)) if fit(np.exp(t))[0] <= fit(lam)[0] else lam
    _, mu, s2, xhx = fit(lam)
    se = float(np.sqrt(s2 / xhx))
    p = float(2 * norm.sf(abs(mu / se)))
    return float(mu), mu - 1.959964 * se, mu + 1.959964 * se, p, float(lam * s2), float(s2)


uris = [u.strip() for u in (DATA / "nepali_sim/conversations.txt").read_text().splitlines() if u.strip()]
eng = {r["nepali_twin"]: r["speakers"].split() for r in csv.DictReader(open(DATA / "english_sim/conversations.tsv"), delimiter="\t")}
nep = {r["uri"]: r["speakers"].split() for r in csv.DictReader(open(DATA / "nepali_sim/conversations.tsv"), delimiter="\t")}
sex = {r["uri"]: r["match"] for r in csv.DictReader(open(ROOT / "results/sim_sex_mix_conversations.csv"))}
SUBSETS = {"all": uris, "sex_exact": [u for u in uris if sex[u] == "exact"]}


def scores(s, ds):
    return {r["uri"]: r for r in csv.DictReader(open(ROOT / "results/raw" / f"scores_{s}_{ds}.csv"))}


rows = []
for cond, (nds, eds) in CONDITIONS.items():
    sc = {s: (scores(s, nds), scores(s, eds)) for s in SYSTEMS}
    for sub, us in SUBSETS.items():
        ge, gn = groups_of([eng[u] for u in us]), groups_of([nep[u] for u in us])
        for comp in COMPONENTS:
            fam = []
            for s in SYSTEMS:
                n, e = sc[s]
                d = 100 * np.array([float(n[u][f"{comp}_no_collar"]) - float(e[u.replace("nepsim_", "engsim_")][f"{comp}_no_collar"]) for u in us])
                blo, bhi, bp, red = twoway_boot(d, ge, gn)
                mu, mlo, mhi, mp, vu, ve = mixed(d, [eng[u] for u in us])
                fam.append({"condition": cond, "config": LABEL[s], "system": s, "subset": sub, "component": comp, "n": len(d),
                            "n_eng_groups": int(ge.max() + 1), "largest_eng_group": int(np.bincount(ge).max()),
                            "n_eng_speakers": len({x for u in us for x in eng[u]}), "n_nep_sets": int(gn.max() + 1),
                            "mean_d_pts": round(float(d.mean()), 2),
                            "twoway_ci95_lo": round(float(blo), 2), "twoway_ci95_hi": round(float(bhi), 2),
                            "twoway_p": round(float(bp), 4), "twoway_reading_2pt": reading(blo, bhi), "twoway_redrawn": red,
                            "mm_mu_pts": round(mu, 2), "mm_ci95_lo": round(mlo, 2), "mm_ci95_hi": round(mhi, 2),
                            "mm_p": round(mp, 4), "mm_reading_2pt": reading(mlo, mhi),
                            "mm_var_eng_speaker": round(vu, 3), "mm_var_residual": round(ve, 3)})
            for key in ("twoway", "mm"):
                for r, a in zip(fam, holm([r[f"{key}_p"] for r in fam])):
                    r[f"{key}_p_holm"] = round(a, 4)
            rows += fam

with open(ROOT / "results/posthoc_twin_clustered.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(f"{r['condition']:12} {r['subset']:9} {r['component']:4} {r['config']:3} n={r['n']} g={r['n_eng_groups']} d {r['mean_d_pts']:6.2f} "
          f"2way [{r['twoway_ci95_lo']:6.2f},{r['twoway_ci95_hi']:6.2f}] holm {r['twoway_p_holm']:.4f} {r['twoway_reading_2pt']:8} "
          f"mm {r['mm_mu_pts']:6.2f} [{r['mm_ci95_lo']:6.2f},{r['mm_ci95_hi']:6.2f}] holm {r['mm_p_holm']:.4f} {r['mm_reading_2pt']:8} "
          f"var u {r['mm_var_eng_speaker']} e {r['mm_var_residual']} redrawn {r['twoway_redrawn']}")
