# v2 데이터 재구성

[English](README.md) | 한국어

이 폴더에는 v2 데이터를 구성하고 클립 목록을 작성하는 데 사용한 스크립트가 있습니다.
학생 모델의 클립 목록은 `data/provenance_v2.csv`, 교사 모델의 클립 목록은 `B_T_<n>/data/provenance_v2.csv`이며 v1 데이터의 목록인 `provenance_v1.csv`도 이 폴더의 스크립트로 작성했습니다.
입력 폴더와 출력 폴더는 로컬 컴퓨터에서 실행할 때 사용한 경로가 파일 상단의 상수로 지정되어 있으므로 실행하기 전에 이 값을 변경해야 합니다.
스크립트의 주석은 한국어로 작성했습니다.

## 내려받을 출처

| 출처 | 사용한 자료 | 내려받는 위치 |
|---|---|---|
| AI Hub 71296 | 발걸음, 망치질, 변기 물 내림, 샤워, 암반 드릴, 교통 소음, 확성기 | aihub.or.kr에서 이용을 신청합니다(데이터셋 71296). 이용 약관은 재배포를 허용하지 않습니다 |
| CHiME-6 | dev S02, S09와 eval S01, S21의 Kinect 배열 CH1, 전사 파일 | OpenSLR 150 |
| FSD50K | `Drill` 클립과 15초 이상인 생활 소리 클립 | Zenodo 4060432 |
| BBC Sound Effects | `lists/bbc_drill_ids.csv`에 기록된 드릴 녹음 16개 | sound-effects.bbcrewind.co.uk(RemArc 라이선스, 재배포를 허용하지 않습니다) |

## 실행 순서

1. `index_aihub.py`는 AI Hub 71296의 파일마다 지문을 계산합니다.
   지문은 오프셋 300,000에서 읽은 8 KB의 MD5 값과 파일 크기로 구성됩니다.
2. `cut_chime6_voice.py`는 CHiME-6 전사에서 시간이 겹치는 발화를 하나의 구간으로 통합하고 15.2초 이상인 말소리 구간마다 15초 길이의 클립 하나를 추출하여 `lists/chime6_voice_candidates.csv`에 기록합니다.
   클립을 추출할 Kinect 배열은 구간마다 번갈아 선택합니다.
3. `drill_durations.py`와 `fetch_drill.py`는 FSD50K의 `Drill` 클립과 메타데이터를 수집하여 `lists/drill_fetched.csv`에 기록합니다.
   `home_candidates.py`와 `fetch_home.py`는 15초 이상인 FSD50K의 생활 소리 클립 가운데 요리, 식사, 작업 라벨이 있고 제외 라벨(말소리, 물소리, 발걸음, 도구, 문, 동물 등)이 없는 클립을 수집합니다.
   이 가운데 140개를 업로더별로 번갈아 선택하여(시드 42) `lists/home_fetched.csv`에 기록합니다.
   라벨 집합은 KAMPA의 `gate_external_candidates.py`에 정의된 것을 사용합니다.
4. `build_manifest.py`는 녹음을 네 분할에 배정하고 아래 규칙에 따라 클립을 선택하여 `manifest_v2.csv`에 기록합니다.
5. `materialize.py`는 선택한 클립을 두 저장소의 폴더 구조에 맞게 저장하고 `provenance_v2.csv`를 작성합니다.
6. `make_provenance_v2.py`는 `provenance_v2.csv`를 저장소별로 분할합니다.

`index_amark.py`, `confirm_blob.py`, `make_provenance_v1.py`는 v1 파일의 출처를 AI Hub에서 추적하는 스크립트입니다.
지문으로 후보 파일을 검색한 뒤 파일 전체의 git blob SHA-1 값을 비교하여 일치 여부를 확인합니다.

## `build_manifest.py`의 규칙

1. 같은 녹음이 여러 분할에 포함되지 않도록 데이터를 교사 모델의 데이터(T), 학생 모델의 정답 데이터(L), 미라벨 데이터(U), 시험 데이터(E)의 네 분할로 구성하고 녹음마다 한 분할에만 배정합니다.
   녹음을 구분하는 단위는 AI Hub에서는 파일 이름에 기록된 녹음일, Freesound에서는 업로더, BBC에서는 음반(ID의 앞 다섯 자리), CHiME-6에서는 세션입니다.
2. 녹음은 규모가 큰 것부터 차례로, 클래스별 목표 비율에 가장 미치지 못한 분할에 배정합니다(시드 42). CHiME-6의 세션은 T에 S02, L에 S21, U에 S09, E에 S01로 고정합니다.
3. 클래스마다 교사 모델용 클립 50개(`others`는 실내와 실외 절반씩 100개), 정답 클립 10개, 시험 클립 20개를 선택합니다.
   미라벨 데이터는 클립 500개로 구성하며 클래스마다 83개 또는 84개입니다.
4. 한 분할 안에서는 하위 클래스별로 번갈아 클립을 선택하고 같은 하위 클래스 안에서는 녹음별로 번갈아 선택합니다.
5. 클립의 신호는 KAMPA의 `validate_dataset.py`에 정의된 `check_waveform`으로 검사하며 15초 전체와 처음 5초에서 레벨, 피크, 클리핑을 확인합니다.
   3초 이상 이어지는 무음 구간(|x| < 0.01)이 있는 클립은 `WARN`으로 표시하고 분할에 필요한 클립이 부족할 때만 사용합니다.
6. 15초보다 긴 녹음에서는 처음 5초의 RMS가 가장 큰 15초 구간을 0.5초 간격으로 탐색하여 추출하며 한 녹음에서 추출한 구간은 서로 겹치지 않습니다.
   AI Hub 파일은 길이가 이미 15초이므로 그대로 복사합니다.
