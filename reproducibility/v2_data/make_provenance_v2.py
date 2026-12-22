"""v2/provenance_v2.csv 를 두 저장소 경로(B_T_n/data/…, data_source_*/…)로 나누고 문자열을 영어로 바꾼다."""
import csv

W = "/mnt/c/Users/user/Downloads/HSHKD-A-Mark_work"
BT = {"mark2.5.0": "B_T_1", "mark2.6.0": "B_T_2", "mark2.7.0": "B_T_3", "mark2.8.0": "B_T_4", "mark2.9.0": "B_T_5"}
LICENSE = {"AI Hub 71296 이용약관(재배포 불가)": "AI Hub terms of use (no redistribution)",
           "BBC RemArc 연구·교육용(재배포 불가)": "BBC RemArc licence, personal/educational/research use (no redistribution)"}
TITLE = {"중량충격음_a": "A.floor_noise_1.heavy_impact_a.adult_footsteps", "중량충격음_b": "A.floor_noise_1.heavy_impact_b.child_footsteps",
         "중량충격음_c": "A.floor_noise_1.heavy_impact_c.hammering", "생활소음_a": "A.floor_noise_3.household_a.toilet_flush",
         "생활소음_b": "A.floor_noise_3.household_b.shower", "건설장비_c": "B.construction_1.equipment_c.rock_drill",
         "상가건물_a": "C.business_1.commercial_a.outdoor_loudspeaker", "교통소음_1": "D.traffic_1.car_a.car_at_night",
         "교통소음_2": "D.traffic_2.truck_a.delivery_truck_at_night", "교통소음_3": "D.traffic_3.motorcycle_a.motorcycle_at_night",
         "교통소음_4": "D.traffic_4.other_a.crosswalk_signal_at_night"}
SPLIT = {"T": "teacher", "L": "student_labeled", "U": "student_unlabeled", "E": "student_test"}


def title(t):
    for k, v in TITLE.items():
        if k in t:
            return f"{t[:2]}_{v}"
    return t


rows = list(csv.DictReader(open(f"{W}/v2/provenance_v2.csv", encoding="utf-8")))
out = {"A-Mark-binary-teachers": [], "A-Mark": []}
for r in rows:
    teacher = r["repo"] in BT
    r2 = {"path": f"{BT[r['repo']]}/{r['path']}" if teacher else r["path"], "role": r["role"], "clip_id": r["clip_id"],
          "split": SPLIT[r["split"]], "class": r["class"], "subclass": r["subclass"], "source": r["source"],
          "recording_group": r["recording_group"], "source_id": r["source_id"], "source_file": r["source_file"],
          "start_sec": r["start_sec"], "duration_sec": r["duration_sec"], "quality": r["quality"],
          "license": LICENSE.get(r["license"], r["license"]), "url": r["url"], "title": title(r["title"]), "sha256": r["sha256"]}
    for k, v in r2.items():
        assert not any("가" <= ch <= "힣" for ch in str(v)), (k, v)
    out["A-Mark-binary-teachers" if teacher else "A-Mark"].append(r2)
for repo, rs in out.items():
    with open(f"{W}/repo_prep/{repo}_provenance_v2.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)
    print(repo, len(rs))
