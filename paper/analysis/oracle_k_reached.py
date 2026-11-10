"""How often a run given the true speaker count k actually outputs k speakers.

Reads hyp_speakers and ref_speakers from each oracle run's scores file and stops if any run outputs more
speakers than k. Writes paper/analysis/oracle_k_reached.csv: per set and system, recordings and how many
reached k.
"""
import csv
from pathlib import Path

RAW = Path(__file__).resolve().parents[2] / "results/raw"
OUT = Path(__file__).with_suffix(".csv")
SETS = ["ami", "indic_diarbench_ne", "indicvoices_ne_calls", "nepali_sim", "nepali_sim_rn", "english_sim", "english_sim_rn"]
SYS = {"sherpa_onnx": "S1", "wespeaker_spectral": "S2a", "wespeaker_spectral_silero": "S2b",
       "pyannote_style": "S3", "pyannote31": "S4", "community1": "S5"}

rows = []
for ds in SETS:
    for s, short in SYS.items():
        # community-1 on AMI was scored into its own folder
        p = RAW / "ami/scores_community1_oracle.csv" if (ds, s) == ("ami", "community1") else RAW / f"scores_{s}_oracle_{ds}.csv"
        sc = list(csv.DictReader(open(p)))
        assert all(int(r["hyp_speakers"]) <= int(r["ref_speakers"]) for r in sc), f"{p}: more speakers than k"
        rows.append({"set": ds, "config": short, "recordings": len(sc),
                     "reached_k": sum(int(r["hyp_speakers"]) == int(r["ref_speakers"]) for r in sc)})
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    if r["reached_k"] != r["recordings"]:
        print(r)
