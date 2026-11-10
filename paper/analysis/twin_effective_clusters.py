"""How many independent English speaker groups the twin's 30 pairs amount to.

Takes the group sizes from results/posthoc_twin_clustered.csv (30 conversations, n_eng_groups groups linked by a
shared English speaker, the largest holding largest_eng_group), checks that the remaining groups are single
conversations, and gives Kish's effective number of clusters, (sum of sizes)^2 / sum of squared sizes, and the
most English speakers that any two conversations share (data/english_sim/conversations.tsv).
Writes paper/analysis/twin_effective_clusters.csv.
"""
import csv
from pathlib import Path

R = Path(__file__).resolve().parents[2]
r = next(x for x in csv.DictReader(open(R / "results/posthoc_twin_clustered.csv")) if x["subset"] == "all")
n, g, big = int(r["n"]), int(r["n_eng_groups"]), int(r["largest_eng_group"])
if n - big != g - 1:
    raise SystemExit("other groups are not all single conversations, sizes needed")
sizes = [big] + [1] * (g - 1)
out = {"conversations": n, "english_groups": g, "largest_group": big,
       "kish_effective_clusters": round(sum(sizes) ** 2 / sum(s * s for s in sizes), 1)}
conv = [x["speakers"].split() for x in csv.DictReader(open(R / "data/english_sim/conversations.tsv"), delimiter="\t")]
out["most_english_speakers_shared_by_two"] = max(len(set(a) & set(b)) for i, a in enumerate(conv) for b in conv[i + 1:])
with open(Path(__file__).with_suffix(".csv"), "w", newline="") as f:
    w = csv.DictWriter(f, list(out))
    w.writeheader()
    w.writerow(out)
print(out)
