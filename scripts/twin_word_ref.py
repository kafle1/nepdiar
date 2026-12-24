#!/usr/bin/env python3
"""The twin gap against word-aligned references (ANALYSIS_PLAN.md addendum of 2026-12-24, added after the plan).
Words come from align_words.py. References are built as in sim_reference_sensitivity.py: word spans of the source
recording, gaps under the bridge length closed, cut to the placed region, shifted to its place. Views: bridges of
300 (main), 100 and 500 ms, 50 ms added at both ends, and the main view without the placed regions of recordings
that hold a wildcard word; the released and the +10 dB references are scored beside them. Same outputs, measure and
bootstrap as the planned test.
Beyond the addendum, and decided after its first result: the same gap in seconds of error per minute of scored conversation,
because DER divides by a reference speech time that these rules change by different amounts in the two languages, and
the crossed bootstrap of posthoc_twin_clustered.py on it.
  score   builds the references and writes results/twin_word_ref_quality.csv and _conversations.csv (needs the audio)
  stats   writes results/twin_word_ref.csv from _conversations.csv
  .venv/bin/python scripts/twin_word_ref.py score|stats"""
import csv
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, group_ci, groups_of, twoway_boot
import make_english_sim as eng
import make_nepali_sim as nep
from pyannote.core import Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate
from score import load_annotation
from sim_pause_diagnostic import LANG, SYSTEMS, boot, frame_db
import sim_reference_sensitivity as energy

LABEL = {"sherpa_onnx": "S1", "wespeaker_spectral": "S2a", "wespeaker_spectral_silero": "S2b",
         "pyannote_style": "S3", "pyannote31": "S4", "community1": "S5"}
VIEWS = {"word_300": (300, 0, False), "word_100": (100, 0, False), "word_500": (500, 0, False),
         "word_300_pad50": (300, 50, False), "word_300_no_wildcard": (300, 0, True)}
REF = ROOT / "results/cache/sim_word_ref"
CONV = ROOT / "results/twin_word_ref_conversations.csv"
PARTS = ("speech", "miss", "fa", "conf")  # seconds
ID = {"nepali": "slr54_file_id", "english": "librispeech_id"}


def words(lang):
    d = defaultdict(list)
    for r in nep.read_tsv(ROOT / "results/word_align" / f"{lang}.tsv"):
        d[r["file_id"]].append(r)
    return d


def pieces(ws, bridge, pad):
    m = []
    for a, b in sorted((int(w["start_ms"]) - pad, int(w["end_ms"]) + pad) for w in ws):
        if m and a - m[-1][1] < bridge:
            m[-1][1] = max(m[-1][1], b)
        else:
            m.append([a, b])
    return m


def build(lang):
    data = ROOT / "data" / LANG[lang][0]
    rows, W, stats = nep.read_tsv(data / "placement.tsv"), words(lang), []
    dur = {u: ms / 1000 for u, (_, ms) in nep.conversations(data).items()}
    failed = {i for i, ws in W.items() if ws[0]["word"] == "-1"}
    wild = {i for i, ws in W.items() if any(w["wildcard"] == "1" for w in ws)}
    for view, (bridge, pad, no_wild) in VIEWS.items():
        (REF / view / lang).mkdir(parents=True, exist_ok=True)
        ref, cut, official = defaultdict(list), defaultdict(list), 0
        for r in rows:
            i, a, b, s = r[ID[lang]], int(r["src_start_ms"]), int(r["src_end_ms"]), int(r["placed_start_ms"])
            official += b - a
            if i in failed or (no_wild and i in wild):
                cut[r["uri"]].append(Segment(s / 1000, (s + b - a) / 1000))
                continue
            for p, q in pieces(W[i], bridge, pad):
                p, q = max(a, p), min(b, q)
                if q > p:
                    ref[r["uri"]].append((s + p - a, s + q - a, r["speaker"]))
        for u, T in dur.items():
            (REF / view / lang / f"{u}.rttm").write_text("".join(
                f"SPEAKER {u} 1 {p / 1000:.3f} {(q - p) / 1000:.3f} <NA> <NA> {k} <NA> <NA>\n" for p, q, k in sorted(ref[u])))
            keep = Timeline([Segment(0, T)]).extrude(Timeline(cut[u])) if cut[u] else Timeline([Segment(0, T)])
            (REF / view / lang / f"{u}.uem").write_text("".join(f"{u} 1 {x.start:.3f} {x.end:.3f}\n" for x in keep))
        kept, left_out = sum(q - p for v in ref.values() for p, q, _ in v), sum(1000 * x.duration for v in cut.values() for x in v)
        t = [np.sum([np.bincount(np.arange(p // 10, q // 10), minlength=int(100 * dur[u]) + 100) for p, q, _ in v], axis=0) for u, v in ref.items()]
        stats.append({"lang": lang, "view": view, "overlap_share": round(sum((x > 1).sum() for x in t) / sum((x > 0).sum() for x in t), 4), "ref_min": round(kept / 60000, 2), "official_min": round(official / 60000, 2),
                      "share_of_official": round(kept / (official - left_out), 4), "not_aligned": len(failed), "with_wildcard": len(wild)})
    return stats


def edges(lang):
    """how the placed pieces sit around their words: pieces with no word, and the share of placed time before the first word and after the last"""
    W, none, out, total = words(lang), 0, 0, 0
    rows = nep.read_tsv(ROOT / "data" / LANG[lang][0] / "placement.tsv")
    for r in rows:
        a, b = int(r["src_start_ms"]), int(r["src_end_ms"])
        total += b - a
        inside = [(max(a, int(w["start_ms"])), min(b, int(w["end_ms"]))) for w in W[r[ID[lang]]]
                  if w["word"] != "-1" and int(w["end_ms"]) > a and int(w["start_ms"]) < b]
        if inside:
            out += min(p for p, _ in inside) - a + b - max(q for _, q in inside)
        none += not inside
    return {"pieces": len(rows), "pieces_without_word": none, "before_first_or_after_last_word": round(out / total, 4)}


def quiet_share(lang):
    """share of aligned word time, on the source recording, under the energy trim's own threshold"""
    reader = nep.ZipAudio(nep.SLR / "zips") if lang == "nepali" else eng.LibriAudio(ROOT / "data/librispeech")
    under = tot = 0
    for i, ws in words(lang).items():
        if ws[0]["word"] == "-1":
            continue
        x = reader.read(i)
        db = frame_db(x)
        thr = max(db.max() - 35, np.percentile(db, 10) + 10)  # as in check_nepali_speakers.trim
        on = np.zeros(len(db), bool)
        for p, q in pieces(ws, 0, 0):
            on[p // 10:q // 10] = True
        under += int((db[on] < thr).sum())
        tot += int(on.sum())
    return under / tot


def score(job):
    lang, sfx, system, view = job
    ds, d, out = LANG[lang][0] + sfx, REF / view / lang, []
    data = ROOT / "data" / LANG[lang][0]
    if view in ("as_scored", "strict_10"):
        d, uem_dir = data / "rttm" if view == "as_scored" else energy.STRICT / f"{lang}_10", data / "uem"
    else:
        uem_dir = d
    for u in nep.conversations(data):
        uem = Timeline([Segment(float(p[2]), float(p[3])) for p in map(str.split, open(uem_dir / f"{u}.uem"))], uri=u)
        c = DiarizationErrorRate(collar=0.0, skip_overlap=False)(
            load_annotation(d / f"{u}.rttm", u), load_annotation(ROOT / "results/raw" / ds / f"{system}_rttm" / f"{u}.rttm", u),
            uem=uem, detailed=True)
        out.append({"view": view, "condition": "reverb_noise" if sfx else "clean", "system": LABEL[system], "lang": lang,
                    "conversation": u.split("_", 1)[1], "duration": round(uem.duration(), 3),  # scored time
                    **{k: round(c[n], 3) for k, n in zip(PARTS, ("total", "missed detection", "false alarm", "confusion"))}})
    return out


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main_score():
    with Pool(2) as p:
        p.map(energy.build, LANG)
        stats = [s for st in p.map(build, LANG) for s in st]
        quiet = dict(zip(LANG, p.map(quiet_share, LANG)))
    for s in stats:
        v = [float(w["score"]) for ws in words(s["lang"]).values() for w in ws if w["wildcard"] == "0"]
        s.update({"words": len(v), "mean_word_score": round(float(np.mean(v)), 4), "median_word_score": round(float(np.median(v)), 4),
                  "aligned_under_trim_threshold": round(quiet[s["lang"]], 4), **edges(s["lang"])})
        print(s)
    write(ROOT / "results/twin_word_ref_quality.csv", stats)
    with Pool(4) as p:
        got = p.map(score, [(l, sfx, s, v) for sfx in ("", "_rn") for s in SYSTEMS for v in ("as_scored", "strict_10", *VIEWS) for l in LANG], 1)
    write(CONV, [r for part in got for r in part])


def gaps(key, c, keys, groups):
    cond, system, view = key
    r = {l: np.array([c[l, k] for k in keys]) for l in LANG}
    row = {"condition": cond, "system": system, "view": view}
    for l in LANG:
        t = r[l].sum(0)
        row.update({f"{l}_{n}": f"{100 * x / t[1]:.2f}" for n, x in zip(("der", "miss", "fa", "conf"), (t[2:].sum(), *t[2:]))})
        row.update({f"{l}_min_{n}": f"{60 * x / t[0]:.2f}" for n, x in zip(("der", "miss", "fa", "conf"), (t[2:].sum(), *t[2:]))})
    E = {l: np.column_stack([r[l][:, 2:].sum(1), r[l][:, 2:]]) for l in LANG}
    for what, of in (("", {l: E[l] / r[l][:, 1:2] * 100 for l in LANG}), ("min_", {l: E[l] / r[l][:, :1] * 60 for l in LANG})):
        for j, n in enumerate(("der", "miss", "fa", "conf")):
            d = of["nepali"][:, j] - of["english"][:, j]
            ends = {"": (d.mean(),), "_": boot(d), "_g": group_ci(d, groups)}
            if n in ("der", "conf"):
                ends["_t"] = twoway_boot(d, groups, np.arange(len(d)))[:2]
            for k, v in ends.items():
                row.update({f"d_{what}{n}{k}{e}": f"{x:.2f}" for e, x in zip(("lo", "hi") if k else ("",), v)})
    return row


def main_stats():
    conv = {r["uri"].split("_", 1)[1]: set(r["speakers"].split()) for r in nep.read_tsv(ROOT / "data/english_sim/conversations.tsv")}
    keys = sorted(conv)
    groups, got = groups_of([conv[k] for k in keys]), {}
    with open(CONV, newline="") as f:
        for r in csv.DictReader(f):
            got.setdefault((r["condition"], r["system"], r["view"]), {})[r["lang"], r["conversation"]] = \
                np.array([float(r[k]) for k in ("duration", *PARTS)])
    with Pool(4) as p:
        rows = p.starmap(gaps, [(k, c, keys, groups) for k, c in got.items()], 1)
    write(ROOT / "results/twin_word_ref.csv", rows)


if __name__ == "__main__":
    {"score": main_score, "stats": main_stats}[sys.argv[1]]()
