"""FSD50K 에서 Drill 라벨 클립(7.5초 이상)을 원본 그대로 받는다.

KAMPA fsd50k_fetcher.py 의 RemoteSplitZip(분할 zip Range 추출 + CRC32 검증)을 그대로 쓰고,
전처리(모노·16kHz·15초)는 하지 않는다. 클립마다 업로더·라이선스·제목·태그·PP/PNP 평가를 drill_fetched.csv 에 남긴다.
이미 받은 파일은 건너뛴다.
"""
import csv
import json
import os
import sys
import types

import requests

sys.modules["soundfile"] = types.ModuleType("soundfile")
_vd = types.ModuleType("validate_dataset")
_vd.check_waveform = None
sys.modules["validate_dataset"] = _vd
sys.path.insert(0, "/mnt/d/workspace/journal/codes/KAMPA-audio/KAMPA-binary-teachers/B_T_3/preprocessing")
from fsd50k_fetcher import RemoteSplitZip, get_zenodo_volumes  # noqa: E402

MIN_SEC = 7.5
OUT_DIR = "raw"
os.makedirs(OUT_DIR, exist_ok=True)

cands = [r for r in csv.DictReader(open("drill_candidates.csv")) if float(r["approx_sec"]) >= MIN_SEC]
info = {}
for vol in ("dev", "eval"):
    info.update(json.load(open(f"FSD50K.metadata/{vol}_clips_info_FSD50K.json")))
ratings = json.load(open("FSD50K.metadata/pp_pnp_ratings_FSD50K.json"))

s = requests.Session()
vols = get_zenodo_volumes(s)
zips = {}
rows = []
for r in cands:
    fname, vol = r["fname"], r["vol"]
    path = os.path.join(OUT_DIR, f"{fname}.wav")
    if not os.path.exists(path):
        if vol not in zips:
            zips[vol] = RemoteSplitZip(vols[vol], s)
        data = zips[vol].extract(fname)
        with open(path, "wb") as f:
            f.write(data)
    m = info.get(fname, {})
    rows.append({
        "fname": fname, "vol": vol, "split": r["split"], "labels": r["labels"], "approx_sec": r["approx_sec"],
        "uploader": m.get("uploader", ""), "license": m.get("license", ""), "title": m.get("title", ""),
        "tags": "|".join(m.get("tags", [])), "drill_rating": json.dumps(ratings.get(fname, {}).get("/m/01d380", "")),
        "url": f"https://freesound.org/s/{fname}/", "size_bytes": os.path.getsize(path),
    })
    print(f"[fetch] {fname} ({r['approx_sec']}s)", flush=True)

with open("drill_fetched.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"[fetch] 끝. {len(rows)} 개", flush=True)
