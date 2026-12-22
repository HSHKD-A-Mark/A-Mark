"""manifest_v2.csv 를 A-Mark 저장소 구조 그대로의 파일 묶음(release/)으로 만든다.

교사(mark2.5.0~2.9.0)  data/ 아래 250개 = 대상 50 + others 배경 100(다섯 교사 공통) + 다른 교사 대상 100(교사마다 25씩)
  대상 이름은 v1 과 같다: apartment_thumping · water_toilet/water_shower · construction_drill · construction_hammer · daily_human_talking.
  generate_dataset_index.py 가 파일 이름 속 낱말(thumping·water·construction·daily_human)로 라벨을 정하므로,
  다른 교사 대상은 그 낱말이 없는 이름(others_cross_<짧은 꼬리표>_N)으로 둔다.
학생(mark3.2.0)  data_source_labeled/<클래스>/<클래스>1~10 · data_source_test/<클래스>/<클래스>11~30 ·
  data_source_unlabeled/unlabeled_set_1~500(번호는 클래스가 드러나지 않게 시드 42 로 섞는다).
AI Hub 원본은 바이트 그대로 복사하고, 잘라 쓴 출처(CHiME-6·FSD50K·BBC)는 원본 표본화율·채널·비트 형식 그대로 15초만 쓴다.
파일마다 출처를 provenance_v2.csv 에 남긴다(sha256 포함).
"""
import csv
import hashlib
import os
import random
import shutil
from collections import defaultdict

import soundfile as sf

W = "/mnt/c/Users/user/Downloads/HSHKD-A-Mark_work/v2"
OUT = f"{W}/release"
SEED = 42
TEACHER = {"thumping": "mark2.5.0", "water_sound": "mark2.6.0", "drill_sound": "mark2.7.0",
           "hammer_sound": "mark2.8.0", "human_voice": "mark2.9.0"}
TARGET_NAME = {"thumping": "apartment_thumping", "drill_sound": "construction_drill",
               "hammer_sound": "construction_hammer", "human_voice": "daily_human_talking"}
CROSS_TAG = {"thumping": "thp", "water_sound": "wtr", "drill_sound": "drl", "hammer_sound": "hmr", "human_voice": "vox"}
KEYWORDS = ("thumping", "water", "construction", "daily_human", "unlabeled")
CROSS_PER = 25


def target_name(r):
    if r["cls"] == "water_sound":
        return "water_toilet" if r["sub"] == "toilet_flush" else "water_shower"
    return TARGET_NAME[r["cls"]]


def write_clip(r, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if r["source"] == "aihub71296":
        shutil.copyfile(r["src"], dst)
        return
    info = sf.info(r["src"])
    a = int(round(float(r["start"]) * info.samplerate))
    x, sr = sf.read(r["src"], start=a, frames=int(15 * info.samplerate), dtype="float32", always_2d=True)
    assert len(x) == int(15 * info.samplerate), (r["clip_id"], len(x))
    sf.write(dst, x, sr, subtype=info.subtype)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


rows = list(csv.DictReader(open(f"{W}/manifest_v2.csv", encoding="utf-8")))
if os.path.isdir(OUT):
    shutil.rmtree(OUT)
plan = []  # (row, 저장소, 상대 경로, 역할)
T = defaultdict(list)
for r in rows:
    if r["split"] == "T":
        T[r["cls"]].append(r)
bg = T.pop("others")
assert len(bg) == 100, len(bg)
rng = random.Random(SEED)
for cls, repo in TEACHER.items():
    n = defaultdict(int)
    for r in sorted(T[cls], key=lambda r: r["clip_id"]):
        name = target_name(r); n[name] += 1
        plan.append((r, repo, f"data/{name}_{n[name]}.wav", "teacher_target"))
    for i, r in enumerate(sorted(bg, key=lambda r: r["clip_id"]), 1):
        plan.append((r, repo, f"data/others_{i}.wav", "teacher_others_background"))
    k = 0
    for other in TEACHER:
        if other == cls:
            continue
        pool = sorted(T[other], key=lambda r: r["clip_id"])
        by_sub = defaultdict(list)
        for r in pool:
            by_sub[r["sub"]].append(r)
        subs = sorted(by_sub)
        for s in subs:
            rng.shuffle(by_sub[s])
        picked = []
        while len(picked) < CROSS_PER:
            for s in subs:
                if by_sub[s] and len(picked) < CROSS_PER:
                    picked.append(by_sub[s].pop())
        for r in picked:
            k += 1
            plan.append((r, repo, f"data/others_cross_{CROSS_TAG[other]}_{k}.wav", "teacher_others_cross"))
for split, d, first in (("L", "data_source_labeled", 1), ("E", "data_source_test", 11)):
    by = defaultdict(list)
    for r in rows:
        if r["split"] == split:
            by[r["cls"]].append(r)
    for cls, rs in by.items():
        for i, r in enumerate(sorted(rs, key=lambda r: r["clip_id"]), first):
            plan.append((r, "mark3.2.0", f"{d}/{cls}/{cls}{i}.wav", "student_labeled" if split == "L" else "student_test"))
U = sorted((r for r in rows if r["split"] == "U"), key=lambda r: r["clip_id"])
rng.shuffle(U)
for i, r in enumerate(U, 1):
    plan.append((r, "mark3.2.0", f"data_source_unlabeled/unlabeled_set_{i}.wav", "student_unlabeled"))

for _, repo, rel, role in plan:          # 라벨 낱말 검사: 교사 others 이름에 대상 낱말이 없어야 한다
    if repo != "mark3.2.0" and role != "teacher_target":
        assert not any(k in os.path.basename(rel).lower() for k in KEYWORDS), rel
assert len({(repo, rel) for _, repo, rel, _ in plan}) == len(plan)

prov = []
cache = {}
for r, repo, rel, role in plan:
    dst = os.path.join(OUT, repo, rel)
    key = r["clip_id"]
    if key in cache:                      # 같은 클립을 여러 교사가 쓰면 처음 만든 파일을 복사(바이트 동일)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(cache[key], dst)
    else:
        write_clip(r, dst)
        cache[key] = dst
    prov.append({"repo": repo, "path": rel, "role": role, "clip_id": r["clip_id"], "split": r["split"], "class": r["cls"],
                 "subclass": r["sub"], "source": r["source"], "recording_group": r["group"], "source_id": r["rec_id"],
                 "source_file": os.path.basename(r["src"]), "start_sec": r["start"], "duration_sec": 15,
                 "quality": r["status"], "license": r["license"], "url": r["url"], "title": r["title"], "sha256": sha(dst)})
with open(f"{W}/provenance_v2.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(prov[0]))
    w.writeheader()
    w.writerows(prov)
print("[materialize] 파일", len(prov), "| 고유 클립", len(cache))
