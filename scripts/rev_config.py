#!/usr/bin/env python3
"""Write the config record of a revision experiment: seeds, speakers, source files used (sha256), rendered wavs (sha256),
library versions per env, model files and revisions, machine.
  rev_config.py OUT.json EXP_DIR NAME [--sim DIR] [--e2 DIR] [--extras TSV] [--sources SUMS...] [--note TEXT]"""
import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("exp", type=Path)
ap.add_argument("name")
ap.add_argument("--sim", type=Path)
ap.add_argument("--e2", type=Path)
ap.add_argument("--extras", type=Path)
ap.add_argument("--sources", nargs="*", default=[])
ap.add_argument("--note", default="")
a = ap.parse_args()

sums = {}
for s in a.sources:
    for line in Path(s).read_text().splitlines():
        h, name = line.split("  ", 1)
        sums[Path(name).stem] = (h, name)
cfg = {"experiment": a.name, "note": a.note, "seeds": {"make_nepali_sim.SEED": 2083, "extras": "default_rng([2083, ord(sex)])",
       "pair test": "sim_pair_test.py unchanged: default_rng(0) bootstrap 10,000, sign-flip default_rng(1), bound 0.02",
       "e2": "rev_eer.py: speakers [2083,2], crop lengths [2083,3], file order [2083,5,i], trials [2083,4], bootstrap [0,lang] 2,000"}}
if a.sim:
    conv = list(csv.DictReader(open(a.sim / "conversations.tsv"), delimiter="\t"))
    cfg["speakers"] = {r["uri"]: {"speakers": r["speakers"], "sexes": r["sexes"]} for r in conv}
    used = sorted({r["librispeech_id"] for r in csv.DictReader(open(a.sim / "placement.tsv"), delimiter="\t")})
    cfg["source_files"] = {u: sums[u][0] for u in used}
    cfg["rendered_sha256"] = {d: (a.sim / d / "SHA256SUMS").read_text().splitlines() for d in ("wav", "wav_rn")}
    cfg["plan_files_sha256"] = {f: hashlib.sha256((a.sim / f).read_bytes()).hexdigest() for f in ("placement.tsv", "conversations.tsv", "manifest_rn.tsv", "rirs.npz", "librispeech_utterances.tsv")}
if a.extras:
    cfg["extra_speakers"] = [r for r in csv.DictReader(open(a.extras), delimiter="\t") if r["taken"] == "1"]
if a.e2:
    cfg["e2_speakers"] = json.loads((a.e2 / "speakers.json").read_text())
    meta = json.loads((a.e2 / "crops.json").read_text())
    cfg["e2_crops"] = [{**m, "sha256": sums[Path(m["file"]).stem][0]} for m in meta]
cfg["envs"] = {}
for env in ("venv", "venv-pyannote3", "venv-pyannote"):
    py = a.exp / f"env/.{env}/bin/python"
    out = subprocess.run(["uv", "pip", "freeze", "--python", str(py)], capture_output=True, text=True).stdout.split()
    cfg["envs"][env] = {"python": subprocess.run([str(py), "-V"], capture_output=True, text=True).stdout.strip(), "packages": out}
cfg["models"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT / "models").rglob("*.onnx")) + sorted((ROOT / "models").rglob("*.npz"))}
cfg["hf_snapshots"] = sorted(str(p.relative_to(Path.home())) for base in (Path.home() / ".cache/torch/pyannote", Path.home() / ".cache/huggingface/hub")
                             for p in base.glob("models--pyannote--*/snapshots/*"))
cfg["machine"] = {"platform": platform.platform(), "cpu": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(),
                  "cores": subprocess.run(["sysctl", "-n", "hw.ncpu"], capture_output=True, text=True).stdout.strip()}
Path(ROOT / a.out).write_text(json.dumps(cfg, indent=1))
print(f"wrote {a.out}")
