"""v1(논문 가중치를 만든 데이터) 파일마다 출처를 적은 provenance_v1.csv 를 저장소별로 만든다.

v1 파일 지문(amark_index.csv)과 AI Hub 71296 원본 대조 결과(amark_aihub_match.csv: 8KB 지문 후보를 git blob SHA-1 로 확정)를 합친다.
원본을 찾지 못한 파일은 source=unknown 으로 두고, 녹음 장비 정보로 범주까지 좁힌 경우만 note 에 적는다.
"""
import csv
import os
import re

W = "/mnt/c/Users/user/Downloads/HSHKD-A-Mark_work"
OUT = f"{W}/repo_prep"
BT = {"mark2.5.0": "B_T_1", "mark2.6.0": "B_T_2", "mark2.7.0": "B_T_3", "mark2.8.0": "B_T_4", "mark2.9.0": "B_T_5"}
NOTE = {  # 원본 파일은 못 찾았지만 범주까지 좁힌 경우(BWF bext 의 녹음일·내보낸 시각이 USB 의 AI Hub VS 파일과 같은 묶음)
    "construction_drill": "AI Hub 71296 B.construction_1.equipment_c (rock drill), inferred from BWF export time 2022-11-22 07:16-07:17; TS file not available to confirm",
    "drill_sound": "AI Hub 71296 B.construction_1.equipment_c (rock drill), inferred from BWF export time 2022-11-22 07:16-07:17; TS file not available to confirm",
}
FOLDER_EN = {"중량충격음_a": "A.floor_noise_1.heavy_impact_a.adult_footsteps", "중량충격음_b": "A.floor_noise_1.heavy_impact_b.child_footsteps",
             "중량충격음_c": "A.floor_noise_1.heavy_impact_c.hammering", "생활소음_a": "A.floor_noise_3.household_a.toilet_flush",
             "생활소음_b": "A.floor_noise_3.household_b.shower", "생활소음_c": "A.floor_noise_3.household_c.drum_washer",
             "애완동물_a": "A.floor_noise_5.pet_a.dog_bark", "건설장비_d": "B.construction_1.equipment_d.excavator",
             "상가건물_b": "C.business_1.commercial_b.outdoor_ac_unit", "학원시설_a": "C.business_2.academy_a.children_chatter",
             "학원시설_b": "C.business_2.academy_b.music_and_arts_academy"}


def folder_en(folder):
    for k, v in FOLDER_EN.items():
        if k in folder:
            return f"{folder[:2]}_{v}"
    return folder


rows = list(csv.DictReader(open(f"{W}/amark_prov/amark_aihub_match.csv", encoding="utf-8")))
out = {}
for r in rows:
    if r["model"] == "mark3.2.0":
        repo, path = "A-Mark", f"{r['split']}/{r['label']}/{r['file']}" if r["label"] else f"{r['split']}/{r['file']}"
        cls = r["label"] or "unlabeled"
    else:
        repo, path = "A-Mark-binary-teachers", f"{BT[r['model']]}/data/{r['file']}"
        cls = re.sub(r"_?\d+\.wav$", "", r["file"])
    found = r["blob_match"] == "True"
    out.setdefault(repo, []).append({
        "path": path, "class_in_file_name": cls, "size_bytes": r["size"], "git_blob_sha1": r["blob_sha"],
        "source": "aihub71296" if found else "unknown",
        "aihub_folder": folder_en(r["aihub_folder"]) if found else "", "aihub_file": os.path.basename(r["aihub_path"]) if found else "",
        "match": "identical (git blob SHA-1)" if found else "not found",
        "note": "" if found else NOTE.get(cls, ""),
    })
for repo, rs in out.items():
    with open(f"{OUT}/{repo}_provenance_v1.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)
    print(repo, len(rs), "행 | 원본 확정", sum(r["source"] == "aihub71296" for r in rs))
