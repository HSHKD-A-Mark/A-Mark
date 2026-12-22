"""FSD50K 에서 KAMPA 집 배경 규칙(gate_external_candidates.FSD_HOME / FSD_HOME_EXCLUDE)에 맞고 15초 이상인 클립 후보를 센다.

라벨 규칙은 KAMPA 코드에서 그대로 읽는다. 클립 길이는 분할 zip 중앙 목록의 크기로 어림한다(44.1kHz 16비트 모노).
결과는 home_candidates.csv. A-Mark v2 대상 소리(Walk_and_footsteps·Hammer·Drill·물·말소리)는 FSD_HOME_EXCLUDE 에 이미 들어 있다.
"""
import csv, json, re, sys, types, requests
sys.modules["soundfile"] = types.ModuleType("soundfile"); vd = types.ModuleType("validate_dataset"); vd.check_waveform = None; sys.modules["validate_dataset"] = vd
sys.path.insert(0, "/mnt/d/workspace/journal/codes/KAMPA-audio/KAMPA-binary-teachers/B_T_3/preprocessing")
from fsd50k_fetcher import RemoteSplitZip, get_zenodo_volumes  # noqa: E402

src = open("/mnt/d/workspace/journal/codes/KAMPA/preprocessing/gate_external_candidates.py", encoding="utf-8").read()
ns = {}
for name in ("FSD_CHILD_LABELS", "FSD_SPEECH_LABELS", "FSD_HOME", "FSD_HOME_EXCLUDE"):
    m = re.search(rf"^{name} = .*?(?=^\S)", src, re.S | re.M)
    exec(m.group(0), ns)
HOME, EXCL = ns["FSD_HOME"], ns["FSD_HOME_EXCLUDE"]
info = {}
for vol in ("dev", "eval"):
    info.update(json.load(open(f"FSD50K.metadata/{vol}_clips_info_FSD50K.json")))
s = requests.Session(); vols = get_zenodo_volumes(s)
rows = []
for vol in ("dev", "eval"):
    z = RemoteSplitZip(vols[vol], s)
    for r in csv.DictReader(open(f"FSD50K.ground_truth/{vol}.csv")):
        labs = set(r["labels"].split(","))
        act = [a for a, ls in HOME.items() if labs & ls]
        if not act or labs & EXCL:
            continue
        sec = round((z.entries[r["fname"]]["usize"] - 44) / 88200, 2)
        m = info.get(r["fname"], {})
        rows.append({"vol": vol, "fname": r["fname"], "split": r.get("split", "eval"), "activity": act[0], "labels": r["labels"],
                     "approx_sec": sec, "uploader": m.get("uploader", ""), "license": m.get("license", ""), "title": m.get("title", "")})
with open("home_candidates.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
ok = [r for r in rows if r["approx_sec"] >= 15]
print("규칙 통과", len(rows), "| 15초 이상", len(ok), "| 업로더", len({r["uploader"] for r in ok}))
for a in HOME:
    print(a, sum(r["activity"] == a for r in ok))
