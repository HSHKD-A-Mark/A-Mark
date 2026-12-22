"""지문(8KB md5 + 크기)이 맞은 A-Mark 파일마다 AI Hub 원본 전체의 git blob sha 를 계산해 A-Mark blob sha 와 대조한다.

결과는 amark_aihub_match.csv (A-Mark 한 줄에 원본 경로·폴더·blob 일치 여부). 못 찾은 파일은 원본 칸을 비운다.
"""
import csv
import hashlib
import re

W = "/mnt/c/Users/user/Downloads/HSHKD-A-Mark_work/amark_prov"
ai = {(r["fp"], r["size"]): r for r in csv.DictReader(open(f"{W}/aihub_index.csv", encoding="utf-8"))}
am = list(csv.DictReader(open(f"{W}/amark_index.csv")))
cache = {}
out = []
for r in am:
    m = ai.get((r["fp"], r["size"]))
    row = dict(r, cls=r["label"] or re.sub(r"_?\d+\.wav$", "", r["file"]), aihub_path="", aihub_folder="", blob_match="")
    if m:
        p = m["path"]
        if p not in cache:
            data = open(p, "rb").read()
            cache[p] = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        row.update(aihub_path=p, aihub_folder=m["folder"], blob_match=str(cache[p] == r["blob_sha"]))
    out.append(row)
with open(f"{W}/amark_aihub_match.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
n = sum(1 for r in out if r["aihub_path"])
ok = sum(1 for r in out if r["blob_match"] == "True")
print(f"[confirm] A-Mark {len(out)} 개 중 지문 후보 {n}, blob 일치 {ok}, 불일치 {n - ok}", flush=True)
