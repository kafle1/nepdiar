#!/usr/bin/env python3
"""Rebuild the English twin from another LibriSpeech speaker pool with make_english_sim.py unchanged (revision E1, E3).
Only the module's subset list and the NepDiar-Sim folder it reads are pointed elsewhere.
  extras SPEAKERS.TXT SUBSET NF NM OUT       seeded order of a training subset's speakers per sex; the first NF F and NM M are taken
  prep|plan|render_clean|render_rn --subsets a,b --libri DIR --out DIR --nep DIR [--demand-zips DIR] [--workers N]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_english_sim as mes

SEED = 2083  # make_nepali_sim.SEED


def extras(speakers_txt, subset, nf, nm, out):
    rows = [[x.strip() for x in l.split("|")] for l in Path(speakers_txt).read_text().splitlines() if not l.startswith(";")]
    lines = []
    for sex, n in (("F", nf), ("M", nm)):
        pool = sorted((r[0] for r in rows if len(r) >= 3 and r[2] == subset and r[1] == sex), key=int)
        order = np.random.default_rng([SEED, ord(sex)]).permutation(pool)
        lines += [f"{s}\t{sex}\t{i}\t{int(i < n)}\n" for i, s in enumerate(order)]
    Path(out).write_text("speaker\tsex\trank\ttaken\n" + "".join(lines))
    print(f"{subset}: took {nf} F and {nm} M of {len(lines)} speakers")


def main():
    if sys.argv[1] == "extras":
        extras(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6])
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "plan", "render_clean", "render_rn"])
    ap.add_argument("--subsets", required=True)
    ap.add_argument("--libri", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--nep", type=Path, required=True, help="the NepDiar-Sim release folder")
    ap.add_argument("--demand-zips", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    mes.SUBSETS = tuple(a.subsets.split(","))
    mes.NEP = a.nep
    if a.stage == "prep":
        mes.prep(a.libri, a.out, a.workers)
    elif a.stage == "plan":
        mes.plan(a.libri, a.out)
    elif a.stage == "render_clean":
        mes.nep.render_clean(a.out, mes.LibriAudio(a.libri))
    else:
        mes.nep.render_rn(a.out, mes.LibriAudio(a.libri), a.demand_zips)


if __name__ == "__main__":
    main()
