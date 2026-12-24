#!/usr/bin/env python3
"""Figures 1 and 2 of the paper, as vector PDF, from the result files and the source recordings.
  uv run --with matplotlib --with numpy --with soundfile paper/make_figures.py"""
import csv
import io
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/figures"
OUT.mkdir(exist_ok=True)
INK, MUTED, RULE, MARK, WAVE = "#191919", "#5f5f5f", "#d9d9d9", "#257de0", "#b4b4b4"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "axes.linewidth": 0.6,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": INK, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.major.width": 0.6, "ytick.major.width": 0, "pdf.fonttype": 42})


def tsv(p, d="\t"):
    with open(ROOT / p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=d))


# ---- figure 1: one recording per language under the three rules
def trim(x, delta):
    """check_nepali_speakers.trim with its threshold raised by delta dB"""
    n = max(1, 1 + (len(x) - 400) // 160)
    db = 10 * np.log10(np.array([np.mean(x[i * 160:i * 160 + 400] ** 2) for i in range(n)]) + 1e-12)
    on = db > max(db.max() - 35, np.percentile(db, 10) + 10) + delta
    m = []
    for i in np.flatnonzero(on):
        a, b = i * 10, i * 10 + 25
        if m and a - m[-1][1] < 300:
            m[-1][1] = b
        else:
            m.append([a, b])
    T = len(x) * 1000 // 16000
    return [(max(0, a - 20), min(T, b + 20)) for a, b in m if b - a >= 200]


def bridge(ws, gap=300):
    m = []
    for a, b in sorted((int(w["start_ms"]), int(w["end_ms"])) for w in ws):
        if m and a - m[-1][1] < gap:
            m[-1][1] = max(m[-1][1], b)
        else:
            m.append([a, b])
    return m


def example(lang):
    """the recording whose three totals sit closest to its language's medians, 4 to 7 s long, no wildcard word"""
    key = {"nepali": "slr54_file_id", "english": "librispeech_id"}[lang]
    ids = {r[key] for r in tsv(f"data/{lang}_sim/placement.tsv")}
    W = {}
    for r in tsv(f"results/word_align/{lang}.tsv"):
        if r["file_id"] in ids:
            W.setdefault(r["file_id"], []).append(r)
    if lang == "nepali":
        zs = [zipfile.ZipFile(p) for p in sorted((ROOT / "data/slr54/zips").glob("*.zip"))]
        where = {Path(n).stem: (z, n) for z in zs for n in z.namelist() if n.endswith(".flac")}
        read = lambda i: sf.read(io.BytesIO(where[i][0].read(where[i][1])), dtype="float32")[0]
    else:
        where = {p.stem: p for p in (ROOT / "data/librispeech/LibriSpeech").rglob("*.flac")}
        read = lambda i: sf.read(where[i], dtype="float32")[0]
    rows = []
    for i in sorted(W)[::4]:
        if W[i][0]["word"] == "-1" or any(w["wildcard"] == "1" for w in W[i]):
            continue
        x = read(i)
        t = [trim(x, 0), trim(x, 10), bridge(W[i])]
        s = [sum(b - a for a, b in v) for v in t]
        if s[0]:
            rows.append((i, len(x) / 16000, s[1] / s[0], s[2] / s[0], x, t))
    med = np.median([[r[2], r[3]] for r in rows], axis=0)
    r = min((r for r in rows if 4 <= r[1] <= 7), key=lambda r: abs(r[2] - med[0]) + abs(r[3] - med[1]))
    print(lang, r[0], f"{r[1]:.1f} s, +10 dB keeps {r[2]:.3f}, words keep {r[3]:.3f}; medians {med.round(3)} over {len(rows)} recordings")
    return r


fig, axs = plt.subplots(2, 1, figsize=(5.4, 3.5), sharex=True)
picks = {lang: example(lang) for lang in ("nepali", "english")}
for ax, (lang, (i, T, _, _, x, marks)) in zip(axs, picks.items()):
    t = np.arange(len(x)) / 16000
    ax.plot(t[::8], x[::8] / np.abs(x).max(), color=WAVE, lw=0.4, rasterized=True)
    for k, (name, m) in enumerate(zip(("Energy trim", "Trim, 10 dB stricter", "Word alignment"), marks)):
        y = -1.45 - 0.42 * k
        ax.hlines([y] * len(m), [a / 1000 for a, _ in m], [b / 1000 for _, b in m], color=MARK, lw=4.2, capstyle="butt")
        ax.text(-0.1, y, name, ha="right", va="center", fontsize=8)
    ax.text(-0.1, 0, {"nepali": "Nepali\nrecording", "english": "English\nrecording"}[lang], ha="right", va="center", fontsize=8, color=MUTED)
    ax.set_ylim(-2.6, 1.08)
    ax.set_yticks([])
    for s in ("top", "left", "right"):
        ax.spines[s].set_visible(False)
axs[-1].set_xlim(0, max(p[1] for p in picks.values()))
axs[-1].set_xlabel("Time in the source recording (s)")
fig.subplots_adjust(left=0.24, right=0.985, top=0.99, bottom=0.12, hspace=0.12)
fig.savefig(OUT / "edges.pdf", dpi=400)

# ---- figure 2: the clean twin gap under three rules, in DER points and in seconds of error a minute
S = ("S1", "S3", "S4", "S5", "S2a", "S2b")
R = {(r["view"], r["system"]): r for r in tsv("results/twin_word_ref.csv", ",") if r["condition"] == "clean"}
cols = [("as_scored", "Energy trim (as scored)"), ("strict_10", "Trim, 10 dB stricter"), ("word_300", "Word alignment")]
fig, axs = plt.subplots(2, 3, figsize=(5.4, 4.0), sharey=True, sharex="row")
for row, (key, label) in zip(axs, (("d_der", "DER gap, Nepali minus English (points)"), ("d_min_der", "Gap in error time (seconds per minute of conversation)"))):
    for ax, (view, name) in zip(row, cols):
        if key == "d_der":
            ax.axvspan(-2, 2, color="#eeeeee", lw=0, zorder=0)
            ax.set_title(name, fontsize=8.5, pad=5)
        ax.axvline(0, color=MUTED, lw=0.6, zorder=1)
        for y, s in enumerate(S):
            d, lo, hi = (float(R[view, s][key + e]) for e in ("", "_lo", "_hi"))
            ax.plot([lo, hi], [y, y], color=MARK, lw=1.6, solid_capstyle="round", zorder=2)
            ax.plot(d, y, "o", ms=5, color=MARK, mec="white", mew=0.8, zorder=3)
        ax.set_ylim(len(S) - 0.4, -0.6)
        ax.set_yticks(range(len(S)), S)
        ax.tick_params(axis="x", labelsize=8, length=2.5)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=RULE, lw=0.4)
        ax.set_axisbelow(True)
        for e in ("top", "left", "right"):
            ax.spines[e].set_visible(False)
    row[1].set_xlabel(label, fontsize=8.5)
fig.subplots_adjust(left=0.07, right=0.985, top=0.93, bottom=0.11, wspace=0.12, hspace=0.38)
fig.savefig(OUT / "gap.pdf")
print("figures written to", OUT)
