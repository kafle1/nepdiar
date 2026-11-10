#!/usr/bin/env python3
"""Run scripts/sim_pair_test.py unchanged on a rebuilt twin (revision E1, E3). A scratch root gets exactly the files it reads,
renamed to the names it expects, and common.ROOT points there; its sim_pair_test.csv is copied to OUT.
  rev_pair_test.py OUT A_TEMPLATE B_TEMPLATE B_TSV
A takes the test's Nepali role and B its English role; templates name a score CSV with {sys} and {rn} ('' or '_rn'),
e.g. results/raw/scores_{sys}_nepali_sim{rn}.csv. B_TSV is B's conversations.tsv (speakers, for the group check).
Conversation ids are rewritten to nepsim_/engsim_ by their number, so an English-vs-English pair runs through the same code."""
import csv
import runpy
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

out, a_tpl, b_tpl, b_tsv = sys.argv[1:5]
real, root = common.ROOT, Path(tempfile.mkdtemp())
SYSTEMS = ["sherpa_onnx", "wespeaker_spectral", "wespeaker_spectral_silero", "pyannote_style", "pyannote31", "community1"]


def renamed(uri, prefix):
    return prefix + uri.split("_", 1)[1]


(root / "data/nepali_sim").mkdir(parents=True)
(root / "data/english_sim").mkdir(parents=True)
(root / "results/raw").mkdir(parents=True)
rows = list(csv.DictReader(open(b_tsv), delimiter="\t"))
(root / "data/nepali_sim/conversations.txt").write_text("".join(renamed(r["uri"], "nepsim_") + "\n" for r in rows))
with open(root / "data/english_sim/conversations.tsv", "w", newline="") as f:
    w = csv.DictWriter(f, ["uri", "speakers", "nepali_twin"], delimiter="\t", extrasaction="ignore")
    w.writeheader()
    w.writerows({**r, "nepali_twin": renamed(r["uri"], "nepsim_")} for r in rows)
for s in SYSTEMS:
    for rn in ("", "_rn"):
        for tpl, role, prefix in ((a_tpl, "nepali_sim", "nepsim_"), (b_tpl, "english_sim", "engsim_")):
            sc = list(csv.DictReader(open(real / tpl.format(sys=s, rn=rn))))
            with open(root / f"results/raw/scores_{s}_{role}{rn}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, list(sc[0]))
                w.writeheader()
                w.writerows({**r, "uri": renamed(r["uri"], prefix)} for r in sc)
common.ROOT = root
runpy.run_path(str(real / "scripts/sim_pair_test.py"), run_name="__main__")
shutil.copy(root / "results/sim_pair_test.csv", real / out)
print(f"wrote {out}")
