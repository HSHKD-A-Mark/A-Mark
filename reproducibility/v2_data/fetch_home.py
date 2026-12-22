"""home_candidates.csv(15초 이상)에서 집 배경 140개를 골라 원본 그대로 받는다.

활동별 수는 KAMPA FSD_HOME_N 비율(cooking 230 : eating 100 : working 130)을 140개에 맞춘 64·28·48.
활동 안에서는 업로더를 돌아가며 하나씩 고른다(시드 42) — KAMPA rr_by 와 같은 방식. 받은 목록은 home_fetched.csv.
"""
import csv, os, random, sys, types
from collections import defaultdict
import requests
sys.modules["soundfile"] = types.ModuleType("soundfile"); vd = types.ModuleType("validate_dataset"); vd.check_waveform = None; sys.modules["validate_dataset"] = vd
sys.path.insert(0, "/mnt/d/workspace/journal/codes/KAMPA-audio/KAMPA-binary-teachers/B_T_3/preprocessing")
from fsd50k_fetcher import RemoteSplitZip, get_zenodo_volumes  # noqa: E402

N = {"cooking": 64, "eating": 28, "working": 48}
OUT_DIR = "raw_home"
os.makedirs(OUT_DIR, exist_ok=True)
rows = [r for r in csv.DictReader(open("home_candidates.csv", encoding="utf-8")) if float(r["approx_sec"]) >= 15]
rng = random.Random(42)
picked = []
for act, n in N.items():
    by = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["fname"]):
        if r["activity"] == act:
            by[r["uploader"]].append(r)
    ups = sorted(by); rng.shuffle(ups)
    for u in ups:
        rng.shuffle(by[u])
    while len([p for p in picked if p["activity"] == act]) < n and any(by[u] for u in ups):
        for u in ups:
            if by[u] and len([p for p in picked if p["activity"] == act]) < n:
                picked.append(by[u].pop())
s = requests.Session(); vols = get_zenodo_volumes(s); zips = {}
for r in picked:
    path = os.path.join(OUT_DIR, f"{r['fname']}.wav")
    if not os.path.exists(path):
        if r["vol"] not in zips:
            zips[r["vol"]] = RemoteSplitZip(vols[r["vol"]], s)
        open(path, "wb").write(zips[r["vol"]].extract(r["fname"]))
    r["url"] = f"https://freesound.org/s/{r['fname']}/"
    r["size_bytes"] = os.path.getsize(path)
    print(f"[home] {r['fname']} {r['activity']} ({r['approx_sec']}s)", flush=True)
with open("home_fetched.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(picked[0])); w.writeheader(); w.writerows(picked)
print(f"[home] 끝. {len(picked)} 개, 업로더 {len({p['uploader'] for p in picked})}", flush=True)
