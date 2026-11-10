"""Speaker counts of the first, discarded AMI test run of S1 and S2 (for the disclosure in
Section tuning). Reads results/raw/ami/_broken_2026-09-26/ami_pipeline.log, one block per system, and gives
the meetings run and the fewest and most speakers output per meeting.
Writes paper/analysis/first_ami_run.csv.
"""
import csv
import re
from pathlib import Path

R = Path(__file__).resolve().parents[2]
log = (R / "results/raw/ami/_broken_2026-09-26/ami_pipeline.log").read_text().splitlines()
counts, cur = {}, None
for line in log:
    m = re.match(r"=== (\S+) AMI run started", line)
    if m:
        cur = {"sherpa-onnx": "S1", "wespeaker+spectral": "S2"}[m.group(1)]
        counts[cur] = []
    m = re.search(r"speakers=(\d+)", line)
    if m and cur:
        counts[cur].append(int(m.group(1)))
if not counts or not all(counts.values()):
    raise SystemExit(f"no speakers= lines in ami_pipeline.log for {[c for c, v in counts.items() if not v] or 'any run'}")
rows = [{"config": c, "meetings": len(v), "min_speakers": min(v), "max_speakers": max(v)} for c, v in counts.items()]
with open(Path(__file__).with_suffix(".csv"), "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(rows)
