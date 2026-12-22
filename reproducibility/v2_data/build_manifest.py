"""HSHKD A-Mark v2 데이터 목록(manifest_v2.csv)을 만든다.

규모는 A-Mark 설계 그대로다. 교사 5명은 대상 50씩, 학생은 클래스마다 라벨 10·test 20, 라벨 없는 500(클래스마다 83~84).
others 는 KAMPA 배경 규칙(집 녹음 : 바깥 소리 = 1 : 1)을 따른다. 교사 others 의 나머지 절반(다른 교사 대상)은
목록을 파일로 만들 때 교사 대상 클립에서 채우므로 여기에는 없다.

split 은 T(교사) · L(학생 라벨) · U(라벨 없음) · E(test) 넷이고, 녹음 묶음 하나는 한 split 에만 들어간다.
  AI Hub   : 파일 이름의 녹음 날짜(N-10_<yymmdd>_…) — 같은 날 녹음은 범주가 달라도 한 묶음
  FSD50K   : 업로더            BBC : 음반 번호(ID 앞 5자리)            CHiME-6 : 세션(T=S02, U=S09, L=S21, E=S01)
묶음은 split 마다 필요한 수에 비례하게 큰 묶음부터 나눈다(시드 42). 같은 split 안에서는 하위라벨과 묶음을 돌아가며 고른다.

품질 검사는 KAMPA validate_dataset.check_waveform 을 15초 전체와 교사가 실제로 보는 앞 5초에 걸고,
연속 무음(샘플 절댓값 0.01 미만) 3초 이상은 WARN 으로 둔다. PASS 를 먼저 쓰고 모자랄 때만 WARN 을 쓴다.
15초보다 긴 녹음은 앞 5초 RMS 가 가장 큰 15초 창을 고르고(0.5초 간격), 여러 창을 쓰면 서로 겹치지 않게 한다.
"""
import csv
import os
import random
import re
import sys
from collections import Counter, defaultdict

import numpy as np
import soundfile as sf

sys.path.insert(0, "/mnt/d/workspace/journal/codes/KAMPA/preprocessing")
from validate_dataset import check_waveform, max_run_seconds  # noqa: E402

W = "/mnt/c/Users/user/Downloads/HSHKD-A-Mark_work"
CHIME_ROOT = "/mnt/c/Users/user/journal_external_raw"
SEED = 42
SEG, HEAD, HOP, SILENCE_FLOOR, MAX_SILENCE = 15.0, 5.0, 0.5, 0.01, 3.0
CLASSES = ["thumping", "water_sound", "drill_sound", "hammer_sound", "human_voice", "others"]
SPLITS = ["T", "L", "U", "E"]
U_N = dict(zip(CLASSES, [84, 84, 83, 83, 83, 83]))
NEED = {}
for c in CLASSES[:5]:
    NEED[(c, "all")] = {"T": 50, "L": 10, "U": U_N[c], "E": 20}
NEED[("others", "home")] = {"T": 50, "L": 5, "U": 42, "E": 10}
NEED[("others", "outdoor")] = {"T": 50, "L": 5, "U": 41, "E": 10}
CHIME_SPLIT = {"S02": "T", "S09": "U", "S21": "L", "S01": "E"}
AIHUB = {  # 폴더 이름 조각 → (클래스, 종류, 하위라벨)
    "중량충격음_a": ("thumping", "all", "adult_footsteps"), "중량충격음_b": ("thumping", "all", "child_footsteps"),
    "중량충격음_c": ("hammer_sound", "all", "hammering"),
    "생활소음_a": ("water_sound", "all", "toilet_flush"), "생활소음_b": ("water_sound", "all", "shower"),
    "건설장비_c": ("drill_sound", "all", "rock_drill"),
    "상가건물_a": ("others", "outdoor", "loudspeaker"), "교통소음_1": ("others", "outdoor", "car"),
    "교통소음_2": ("others", "outdoor", "truck"), "교통소음_3": ("others", "outdoor", "motorcycle"),
    "교통소음_4": ("others", "outdoor", "crosswalk_signal"),
}
AIHUB_LICENSE = "AI Hub 71296 이용약관(재배포 불가)"


def load_mono(path, start=0.0, dur=None):
    info = sf.info(path)
    a = int(round(start * info.samplerate))
    n = -1 if dur is None else int(round(dur * info.samplerate))
    x, sr = sf.read(path, start=a, frames=n, dtype="float32", always_2d=True)
    return x.mean(axis=1), sr


def gate(x, sr):
    """(status, why, max_silence). status = PASS · WARN · FAIL."""
    if len(x) < int(SEG * sr) - 1:
        return "FAIL", f"길이부족 {len(x)/sr:.2f}s", 0.0
    x = x[:int(SEG * sr)]
    bad = check_waveform(x, sr, min_duration=SEG - 0.01) or check_waveform(x[:int(HEAD * sr)], sr, min_duration=HEAD - 0.01)
    sil = max_run_seconds(np.abs(x) < SILENCE_FLOOR, sr)
    if bad:
        return "FAIL", bad, sil
    return ("WARN", f"연속 무음 {sil:.2f}s", sil) if sil >= MAX_SILENCE else ("PASS", "", sil)


def pick_windows(path, k):
    """앞 5초 RMS 가 큰 순서로 서로 겹치지 않는 15초 창을 최대 k 개 고른다. [(start, status, why, sil)]"""
    x, sr = load_mono(path)
    dur = len(x) / sr
    starts = np.arange(0, dur - SEG + 1e-6, HOP)
    if len(starts) == 0:
        return []
    c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    h = int(HEAD * sr)
    idx = (starts * sr).astype(int)
    rms = np.sqrt((c[np.minimum(idx + h, len(x))] - c[idx]) / h)
    chosen = []
    for i in np.argsort(-rms):
        s = float(starts[i])
        if any(abs(s - t) < SEG for t, *_ in chosen):
            continue
        st, why, sil = gate(x[int(s * sr):int((s + SEG) * sr)], sr)
        if st != "FAIL":
            chosen.append((s, st, why, sil))
        if len(chosen) >= k:
            break
    return sorted(chosen)


# ───────── 후보 풀 ─────────
pool = []  # dict(cls, kind, sub, source, group, src, start, rec_id, license, url, title, lazy)
for r in csv.DictReader(open(f"{W}/amark_prov/aihub_index.csv", encoding="utf-8")):
    hit = [v for k, v in AIHUB.items() if k in r["folder"]]
    if not hit:
        continue
    cls, kind, sub = hit[0]
    name = os.path.basename(r["path"])
    day = re.search(r"N-10_(\d{6})_", name).group(1)
    pool.append(dict(cls=cls, kind=kind, sub=sub, source="aihub71296", group=f"aihub:{day}", src=r["path"], start=0.0,
                     rec_id=f"aihub:{name}", license=AIHUB_LICENSE, url="https://aihub.or.kr (dataSetSn=71296)",
                     title=r["folder"], lazy=True))
for r in csv.DictReader(open(f"{W}/voice_chime6/chime6_voice_candidates.csv", encoding="utf-8")):
    if r["status"] == "FAIL":
        continue
    pool.append(dict(cls="human_voice", kind="all", sub="adult_conversation", source="chime6", group=f"chime6:{r['session']}",
                     src=os.path.join(CHIME_ROOT, r["source_wav"]), start=float(r["start_sec"]), rec_id=f"chime6:{r['session']}",
                     license=r["license"], url=r["url"], title=f"CHiME-6 {r['session']} {r['array']}", lazy=False,
                     status=r["status"], why=r["why"], sil=float(r["max_silence_sec"])))
long_sources = []  # (경로, 창 수, 공통 필드)
for r in csv.DictReader(open(f"{W}/fsd50k/drill_fetched.csv", encoding="utf-8")):
    if float(r["approx_sec"]) >= SEG:
        long_sources.append((f"{W}/fsd50k/raw/{r['fname']}.wav", 1, dict(
            cls="drill_sound", kind="all", sub="power_drill", source="fsd50k", group=f"fsd:{r['uploader']}",
            rec_id=f"freesound:{r['fname']}", license=r["license"], url=r["url"], title=r["title"])))
for r in csv.DictReader(open(f"{W}/bbc/bbc_drill_ids.csv", encoding="utf-8")):
    long_sources.append((f"{W}/bbc/raw/{r['id']}.wav", max(1, int(float(r["sec"]) // SEG)), dict(
        cls="drill_sound", kind="all", sub="hand_drill" if "Hand" in r["description"] else "power_drill", source="bbc_sfx",
        group=f"bbc:{r['id'][:5]}", rec_id=f"bbc:{r['id']}", license="BBC RemArc 연구·교육용(재배포 불가)",
        url=f"https://sound-effects.bbcrewind.co.uk/search?q={r['id']}", title=r["description"])))
HOME_CSV = f"{W}/fsd50k/home_fetched.csv"
if not os.path.exists(HOME_CSV):
    print("[v2] home_fetched.csv 가 아직 없어 집 배경을 건너뜀(시험 실행)")
for r in (csv.DictReader(open(HOME_CSV, encoding="utf-8")) if os.path.exists(HOME_CSV) else []):
    long_sources.append((f"{W}/fsd50k/raw_home/{r['fname']}.wav", 1, dict(
        cls="others", kind="home", sub=r["activity"], source="fsd50k", group=f"fsd:{r['uploader']}",
        rec_id=f"freesound:{r['fname']}", license=r["license"], url=r["url"], title=r["title"])))
for path, k, base in long_sources:
    for s, st, why, sil in pick_windows(path, k):
        pool.append(dict(base, src=path, start=round(s, 2), lazy=False, status=st, why=why, sil=round(sil, 2)))

# ───────── 묶음 → split ─────────
cap = defaultdict(Counter)
for p in pool:
    if p["source"] != "chime6":
        cap[p["group"]][(p["cls"], p["kind"])] += 1
total = Counter()
for g in cap.values():
    total.update(g)
share = {key: {s: NEED[key][s] / sum(NEED[key].values()) * total[key] for s in SPLITS} for key in NEED if total[key]}
got = {s: Counter() for s in SPLITS}
rng = random.Random(SEED)
groups = sorted(cap)
rng.shuffle(groups)
groups.sort(key=lambda g: -sum(cap[g].values()))
assign = {}
for g in groups:
    def score(s):
        return sum(n * (share[k][s] - got[s][k]) / share[k][s] for k, n in cap[g].items() if k in share)
    s = max(SPLITS, key=score)
    assign[g] = s
    got[s].update(cap[g])
for ses, s in CHIME_SPLIT.items():
    assign[f"chime6:{ses}"] = s

# ───────── split 안에서 고르기(하위라벨·묶음 돌아가며) ─────────
def rr_queues(items):
    """하위라벨마다 묶음을 돌아가며 늘어놓은 후보 줄. {하위라벨: [후보, ...]}"""
    by = defaultdict(lambda: defaultdict(list))
    for p in items:
        by[p["sub"]][p["group"]].append(p)
    queues = {}
    for sub in sorted(by):
        gs = sorted(by[sub]); rng.shuffle(gs)
        for g in gs:
            rng.shuffle(by[sub][g])
        seq = []
        while any(by[sub][g] for g in gs):
            for g in gs:
                if by[sub][g]:
                    seq.append(by[sub][g].pop())
        queues[sub] = seq
    return queues


def next_pass(queue, warn):
    """줄에서 PASS 가 나올 때까지 꺼낸다. WARN 은 따로 모으고 FAIL 은 버린다."""
    while queue:
        p = queue.pop(0)
        if p["lazy"]:
            st, why, sil = gate(*load_mono(p["src"], 0.0, SEG))
            p.update(status=st, why=why, sil=round(sil, 2), lazy=False)
        if p["status"] == "PASS":
            return p
        if p["status"] == "WARN":
            warn.append(p)
    return None


rows, short = [], []
for key, need in NEED.items():
    for s in SPLITS:
        queues = rr_queues([p for p in pool if (p["cls"], p["kind"]) == key and assign.get(p["group"]) == s])
        chosen, warn = [], []
        while len(chosen) < need[s] and any(queues.values()):    # 하위라벨을 번갈아 하나씩(PASS 만)
            for sub in sorted(queues):
                if len(chosen) < need[s]:
                    p = next_pass(queues[sub], warn)
                    if p:
                        chosen.append(p)
        chosen += warn[:max(0, need[s] - len(chosen))]
        if len(chosen) < need[s]:
            short.append((key, s, need[s], len(chosen)))
        for p in chosen:
            rows.append(dict(split=s, **{k: p[k] for k in ("cls", "kind", "sub", "source", "group", "rec_id", "src", "start",
                                                          "status", "why", "sil", "license", "url", "title")}))

rows.sort(key=lambda r: (SPLITS.index(r["split"]), CLASSES.index(r["cls"]), r["kind"], r["sub"], r["rec_id"], r["start"]))
for i, r in enumerate(rows):
    r["clip_id"] = f"v2_{i:04d}"
os.makedirs(f"{W}/v2", exist_ok=True)
with open(f"{W}/v2/manifest_v2.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["clip_id", "split", "cls", "kind", "sub", "source", "group", "rec_id", "src", "start",
                                      "status", "why", "sil", "license", "url", "title"])
    w.writeheader()
    w.writerows(rows)

# ───────── 검사 ─────────
g2s = defaultdict(set)
for r in rows:
    g2s[r["group"]].add(r["split"])
assert all(len(v) == 1 for v in g2s.values()), "묶음이 두 split 에 걸침"
assert len({(r["src"], r["start"]) for r in rows}) == len(rows), "같은 클립이 두 번 뽑힘"
print("[v2] 클립", len(rows), "| 묶음", len(g2s), "| WARN", sum(r["status"] == "WARN" for r in rows))
for key in NEED:
    print(key, {s: sum(1 for r in rows if (r["cls"], r["kind"]) == key and r["split"] == s) for s in SPLITS},
          "| 출처", dict(Counter(r["source"] for r in rows if (r["cls"], r["kind"]) == key)))
print("[v2] 모자람", short if short else "없음")
