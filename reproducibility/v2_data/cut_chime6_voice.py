"""HSHKD A-Mark v2 의 voice 후보를 CHiME-6 어른 대화에서 15초로 자른다.

KAMPA gate_external_candidates.chime6_candidates 와 같은 규칙을 15초에 맞춘 것이다.
- 전사 발화 구간을 이어 붙이고, 15.2초 이상 이어진 구간마다 클립 하나(시작 = 구간 시작 + 0.1초)
- Kinect 배열(U01~U06 CH1)을 돌려 가며 쓴다. 같은 세션의 배열은 같은 녹음이므로 split 단위는 세션이다.
- 품질 검사는 KAMPA validate_dataset 의 check_waveform(음량·진폭·클리핑)과
  연속 무음(샘플 절댓값 0.01 미만) 3초 이상 WARN 을 그대로 쓴다.
원본이 16kHz 모노라 다시 표본화하지 않고 PCM16 그대로 저장한다. 결과 목록은 chime6_voice_candidates.csv.
"""
import csv
import glob
import hashlib
import json
import os
import re
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, "/mnt/d/workspace/journal/codes/KAMPA/preprocessing")
from validate_dataset import check_waveform, max_run_seconds  # noqa: E402

EXT = "/mnt/c/Users/user/journal_external_raw"
SESSIONS = {"S02": "dev", "S09": "dev", "S01": "eval", "S21": "eval"}
SEG_SEC, MIN_REGION, SILENCE_FLOOR, MAX_SILENCE = 15.0, 15.2, 0.01, 3.0
OUT_DIR = "clips"
os.makedirs(OUT_DIR, exist_ok=True)


def t(s):
    h, m, x = s.split(":")
    return int(h) * 3600 + int(m) * 60 + float(x)


rows = []
for ses, part in SESSIONS.items():
    jp = glob.glob(f"{EXT}/chime6_meta/**/transcriptions/{part}/{ses}.json", recursive=True)[0]
    wavs = sorted(glob.glob(f"{EXT}/chime6_audio/**/{ses}_U0?.CH1.wav", recursive=True))
    iv = sorted((t(u["start_time"]), t(u["end_time"])) for u in json.load(open(jp)))
    merged = []
    for a, b in iv:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    regions = [r for r in merged if r[1] - r[0] >= MIN_REGION]
    for j, (a, b) in enumerate(regions):
        w = wavs[j % len(wavs)]
        arr = re.search(r"_(U0\d)\.CH1", w).group(1)
        start = round(a + 0.1, 2)
        info = sf.info(w)
        assert info.samplerate == 16000 and info.channels == 1, (w, info.samplerate, info.channels)
        n = int(SEG_SEC * info.samplerate)
        x, _ = sf.read(w, start=int(round(start * info.samplerate)), frames=n, dtype="float32")
        bad = check_waveform(x, info.samplerate, min_duration=SEG_SEC)
        sil = max_run_seconds(np.abs(x) < SILENCE_FLOOR, info.samplerate)
        name = f"chime6_{ses}_{arr}_t{int(start):05d}.wav"
        path = os.path.join(OUT_DIR, name)
        if bad is None:
            sf.write(path, x, info.samplerate, subtype="PCM_16")
            digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
        else:
            digest = ""
        rows.append({
            "file": name if bad is None else "", "session": ses, "part": part, "array": arr,
            "source_wav": os.path.relpath(w, EXT), "start_sec": start, "end_sec": round(start + SEG_SEC, 2),
            "region_sec": round(b - a, 2), "status": "FAIL" if bad else ("WARN" if sil >= MAX_SILENCE else "PASS"),
            "why": bad or (f"연속 무음 {sil:.2f}s" if sil >= MAX_SILENCE else ""), "max_silence_sec": round(sil, 2),
            "license": "CC BY-SA 4.0", "url": "https://openslr.org/150", "sha256": digest,
        })
    print(f"[cut] {ses}: 구간 {len(regions)}", flush=True)

with open("chime6_voice_candidates.csv", "w", newline="", encoding="utf-8") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
print("[cut] 끝", {s: sum(r["status"] == s for r in rows) for s in ("PASS", "WARN", "FAIL")}, flush=True)
