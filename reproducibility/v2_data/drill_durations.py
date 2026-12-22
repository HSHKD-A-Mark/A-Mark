import csv, sys, types, requests
sys.modules["soundfile"] = types.ModuleType("soundfile"); vd = types.ModuleType("validate_dataset"); vd.check_waveform = None; sys.modules["validate_dataset"] = vd
sys.path.insert(0, "/mnt/d/workspace/journal/codes/KAMPA-audio/KAMPA-binary-teachers/B_T_3/preprocessing")
from fsd50k_fetcher import RemoteSplitZip, get_zenodo_volumes
s = requests.Session(); vols = get_zenodo_volumes(s)
rows = []
for vol in ("dev", "eval"):
    gt = [r for r in csv.DictReader(open(f"FSD50K.ground_truth/{vol}.csv")) if "Drill" in r["labels"].split(",")]
    z = RemoteSplitZip(vols[vol], s)
    for r in gt:
        e = z.entries[r["fname"]]
        rows.append([vol, r["fname"], r.get("split", "eval"), r["labels"], e["usize"], round((e["usize"] - 44) / 88200, 2)])
with open("drill_candidates.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["vol", "fname", "split", "labels", "usize", "approx_sec"]); w.writerows(rows)
d = sorted(r[5] for r in rows)
print("개수", len(d), "15초 이상", sum(x >= 15 for x in d), "10초 이상", sum(x >= 10 for x in d), "5초 이상", sum(x >= 5 for x in d), "중앙값", d[len(d)//2])
