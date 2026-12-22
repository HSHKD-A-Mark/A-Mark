"""AI Hub 71296 원본 wav 의 지문(오프셋 300000 에서 8KB md5)과 크기를 CSV 로 남긴다.

A-Mark 파일과 대조할 때는 지문으로 후보를 찾고, 후보만 전체 md5 / git blob sha 로 확정한다.
이미 적은 경로는 건너뛰므로 중간에 멈춰도 다시 돌리면 이어서 한다.
"""
import csv
import hashlib
import os
import sys

ROOT = "/mnt/d/workspace/journal/datasets_raw/aihub_raw/71296/extracted"
OUT = sys.argv[1]
OFFSET, SIZE = 300000, 8192


def fingerprint(path):
    with open(path, "rb") as f:
        f.seek(OFFSET)
        return hashlib.md5(f.read(SIZE)).hexdigest()


done = set()
if os.path.exists(OUT):
    with open(OUT, newline="", encoding="utf-8") as f:
        done = {r["path"] for r in csv.DictReader(f)}

new = not os.path.exists(OUT)
with open(OUT, "a", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["path", "folder", "size", "fp"])
    n = 0
    for folder in sorted(os.listdir(ROOT)):
        d = os.path.join(ROOT, folder)
        if not os.path.isdir(d) or not folder.startswith(("TS_", "VS_")):
            continue
        for name in sorted(os.listdir(d)):
            if not name.endswith(".wav"):
                continue
            p = os.path.join(d, name)
            if p in done:
                continue
            w.writerow([p, folder, os.path.getsize(p), fingerprint(p)])
            n += 1
            if n % 500 == 0:
                f.flush()
                print(f"[index] {n} 개, 지금 폴더 {folder}", flush=True)
print(f"[index] 끝. 새로 적은 파일 {n} 개", flush=True)
