# v2 데이터 다시 만들기

[English](README.md) | 한국어

이 폴더의 스크립트가 v2 클립 목록인 `data/provenance_v2.csv`(학생)와 `B_T_<n>/data/provenance_v2.csv`(교사), 그리고 v1
목록인 `provenance_v1.csv`를 만들었다. 스크립트는 로컬 컴퓨터에서 한 번 돌렸으므로 입력 폴더와 출력 폴더를 파일 맨 위의
상수로 정해 두었고, 실행하기 전에 이 값을 바꿔야 한다. 스크립트의 주석은 한국어다.

## 내려받을 출처

| 출처 | 쓰는 것 | 받는 곳 |
|---|---|---|
| AI Hub 71296 | 발걸음, 망치질, 변기 물 내림, 샤워, 암반 드릴, 교통 소음, 확성기 | aihub.or.kr에서 신청한다(데이터셋 71296). 이용 약관은 재배포를 허용하지 않는다 |
| CHiME-6 | dev S02, S09와 eval S01, S21의 Kinect 배열 CH1, 전사 파일 | OpenSLR 150 |
| FSD50K | `Drill` 클립과 15초 이상인 생활 소리 클립 | Zenodo 4060432 |
| BBC Sound Effects | `lists/bbc_drill_ids.csv`에 적힌 드릴 녹음 16개 | sound-effects.bbcrewind.co.uk(RemArc 라이선스, 재배포를 허용하지 않는다) |

## 순서

1. `index_aihub.py`는 AI Hub 71296 파일마다 지문을 계산한다. 지문은 오프셋 300,000에서 읽은 8 KB의 MD5와 파일 크기다.
2. `cut_chime6_voice.py`는 CHiME-6 전사에서 겹치는 발화를 합치고, 15.2초 이상인 말소리 구간마다 Kinect 배열을 돌려 가며
   15초 클립 하나를 잘라 `lists/chime6_voice_candidates.csv`에 쓴다.
3. `drill_durations.py`와 `fetch_drill.py`는 FSD50K `Drill` 클립과 그 메타데이터를 `lists/drill_fetched.csv`에 모은다.
   `home_candidates.py`와 `fetch_home.py`는 15초 이상인 FSD50K 생활 소리 클립 가운데 요리, 식사, 작업 라벨이 있고 제외
   라벨(말소리, 물소리, 발걸음, 도구, 문, 동물 등)이 없는 클립을 모은다. 업로더를 돌려 가며 시드 42로 140개를 골라
   `lists/home_fetched.csv`에 쓴다. 라벨 묶음은 KAMPA의 `gate_external_candidates.py`에서 읽는다.
4. `build_manifest.py`는 녹음을 네 분할에 배정하고 아래 규칙으로 클립을 골라 `manifest_v2.csv`에 쓴다.
5. `materialize.py`는 두 저장소의 폴더 구조대로 클립을 쓰고 `provenance_v2.csv`를 함께 쓴다.
6. `make_provenance_v2.py`는 `provenance_v2.csv`를 저장소별로 나눈다.

`index_amark.py`, `confirm_blob.py`, `make_provenance_v1.py`는 v1 파일을 AI Hub까지 거슬러 추적한다. 지문으로 후보를 찾고,
파일 전체의 git blob SHA-1을 비교해 일치를 확인한다.

## `build_manifest.py`의 규칙

1. 네 분할은 교사(T), 학생의 정답 데이터(L), 정답 없는 데이터(U), 시험 데이터(E)이며, 녹음 하나는 한 분할에만 들어간다.
   녹음 하나는 파일 이름에 있는 AI Hub 녹음일 하루, Freesound 업로더 한 명, BBC 음반 한 장(ID 앞 다섯 자리), CHiME-6 세션
   하나다.
2. 녹음은 큰 것부터, 클래스마다 목표 몫에 가장 못 미치는 분할에 배정한다(시드 42). CHiME-6 세션은 T에 S02, L에 S21, U에
   S09, E에 S01로 고정한다.
3. 클래스마다 교사용 클립 50개(`others`는 실내와 실외 절반씩 100개), 정답 클립 10개, 시험 클립 20개를 두고, 정답 없는
   데이터는 500개(클래스마다 83개나 84개)다.
4. 한 분할 안에서는 하위 클래스마다 돌아가며 클립을 고르고, 하위 클래스 안에서는 녹음마다 돌아가며 고른다.
5. KAMPA `validate_dataset.py`의 `check_waveform`이 15초 전체와 앞 5초에서 레벨, 피크, 클리핑을 검사한다. 3초 이상 조용한
   구간(|x| < 0.01)이 있으면 그 클립을 `WARN`으로 표시하고, `WARN` 클립은 분할의 클립이 모자랄 때만 쓴다.
6. 15초보다 긴 녹음에서는 앞 5초의 RMS가 가장 큰 15초 창을 고르고(0.5초 간격), 한 녹음에서 고른 창은 서로 겹치지 않는다.
   AI Hub 파일은 이미 15초라서 그대로 복사한다.
