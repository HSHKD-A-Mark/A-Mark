"""A-Mark 학생(mark3.2.0)과 교사 5명(mark2.5.0~2.9.0)의 원본 wav 지문 CSV 를 만든다.

학생은 USB 사본을 읽고, 교사는 GitHub 저장소 data/ 의 파일에서 지문 구간 8KB 만 Range 요청으로 받는다.
git blob sha 를 같이 적어 두어, AI Hub 후보를 찾은 뒤 원본 파일의 blob sha 와 대조해 확정할 수 있게 한다.
"""
import csv
import hashlib
import json
import os
import subprocess
import sys
import urllib.request

OUT = sys.argv[1]
OFFSET, SIZE = 300000, 8192
STUDENT = "/mnt/d/workspace/journal/codes/mark3.2.0"
TEACHERS = ["mark2.5.0", "mark2.6.0", "mark2.7.0", "mark2.8.0", "mark2.9.0"]
TOKEN = subprocess.check_output(["gh", "auth", "token"], text=True).strip()


def git_blob_sha(path):
    data = open(path, "rb").read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def local_fp(path):
    with open(path, "rb") as f:
        f.seek(OFFSET)
        return hashlib.md5(f.read(SIZE)).hexdigest()


def remote_fp(repo, path):
    req = urllib.request.Request(
        f"https://raw.githubusercontent.com/SujinAhn21/{repo}/HEAD/{urllib.request.quote(path)}",
        headers={"Authorization": f"token {TOKEN}", "Range": f"bytes={OFFSET}-{OFFSET + SIZE - 1}"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return hashlib.md5(r.read()).hexdigest()


with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["model", "split", "label", "file", "size", "blob_sha", "fp"])
    for split in ["data_source_labeled", "data_source_test", "data_source_unlabeled"]:
        base = os.path.join(STUDENT, split)
        for root, _, files in os.walk(base):
            for name in sorted(files):
                if not name.endswith(".wav"):
                    continue
                p = os.path.join(root, name)
                label = os.path.relpath(root, base) if root != base else ""
                w.writerow(["mark3.2.0", split, label, name, os.path.getsize(p), git_blob_sha(p), local_fp(p)])
        print(f"[amark] {split} 끝", flush=True)
    for repo in TEACHERS:
        tree = json.loads(subprocess.check_output(
            ["gh", "api", f"repos/SujinAhn21/{repo}/git/trees/HEAD?recursive=1"], text=True))
        items = [t for t in tree["tree"] if t["type"] == "blob" and t["path"].startswith("data/") and t["path"].endswith(".wav")]
        for t in items:
            name = t["path"].split("/", 1)[1]
            w.writerow([repo, "data", "", name, t["size"], t["sha"], remote_fp(repo, t["path"])])
        f.flush()
        print(f"[amark] {repo} {len(items)} 개 끝", flush=True)
