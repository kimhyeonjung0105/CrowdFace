# CrowdFace — 머리를 세어 인파 사고를 미리 알린다

**📖 [사용 설명서 (그림 포함)](docs/사용설명서.md)** · 브라우저 앱: `python src/app.py`

강남대학교 컴퓨터비전 미니프로젝트 · 202104183 김현중, 202204201 김태섭

높은 곳에 달린 CCTV 영상에서 사람의 **머리**를 찾아 인원을 세고, 바닥 넓이로 나눠 **㎡당 인원**을 구한 뒤, 위험 단계가 5초 이어지면 경보합니다. 머리를 추적해 평소와 다른 움직임(갑자기 뛰기·흩어짐)도 보조로 알립니다.

- 최종 머리 모델: [Release v1.0-final](https://github.com/kimhyeonjung0105/CrowdFace/releases/tag/v1.0-final) (`head_general_m.pt`, YOLO11m)
- 개발 과정 전체(실험·평가 스크립트 55개, 중간 결과, 학습 기록 31개): [`dev-full` 태그](https://github.com/kimhyeonjung0105/CrowdFace/tree/dev-full)
- 모델 개선 과정 보고서: [results/yolo_improvement_report.pdf](results/yolo_improvement_report.pdf)

## 동기

- 2022년 이태원 골목은 ㎡당 7.7~10.7명까지 밀집해 159명이 숨졌습니다. 첫 112 신고는 참사 약 3시간 41분 전이었습니다(국과수 분석, 서울신문 2023-01-13).
- 행정안전부 「다중운집인파사고 안전관리 가이드라인」(2024.9)은 실외에서 ㎡당 **3~4명 주의 · 5명 위험**을 기준으로 둡니다.
- 사람이 CCTV를 보며 세기는 어렵고, 붐빌수록 몸이 가려져 전신 탐지로는 셀 수 없습니다.

## 시스템 구조 (기존 기능 X + 추가 기능 Y)

| 단계 | 내용 | 구분 |
|---|---|---|
| 사람 탐지 | COCO로 학습된 YOLO11의 전신 탐지 (코드 수정 없음) | 기존 기능 X |
| 머리 탐지 | 같은 Ultralytics 학습 코드로 머리 1종을 직접 학습 (공개 머리 가중치 안 씀) | 추가 기능 Y① |
| 밀도·경보 | 바닥 네 점 원근 변환(직접 구현) → 2m 칸마다 ㎡당 인원 → 같은 단계 5초 지속 시 경보 | 추가 기능 Y② |
| 이상행동 | 머리 ID 추적 → 바닥 위 속도 → 처음 10초(평소) 대비 z점수 | 보조 경보 |

붐비면 전신이 가려집니다. 시부야 교차로 영상(한 화면 평균 258명)에서 전신 YOLO의 인원 오차는 프레임당 241명이었습니다. 그래서 인원은 머리로 세고, 전신 탐지는 발 위치 보정에만 씁니다.

## 결과

### 머리 모델 개선 4단계 (시험 영상 HT21-03 시부야 40초, 학습에 안 씀)

| 단계 | 모델 | 바꾼 것 | 재현율 | 정밀도 | 인원 오차(MAE) |
|---|---|---|---|---|---|
| 1 | head_base | CrowdHuman 머리 학습 (YOLO11n, 무시 영역은 회색 칠) | 61.0% | 84.7% | 71.8명 |
| 2 | head_ign | 무시 영역을 **손실에서 빼기** (Ultralytics 손실 직접 수정) | 69.4% | 77.7% | 28.0명 |
| 3 | head_general | YOLO11s + 높은 카메라·빽빽한 사진·배경 섞기 (19,259장) | 73.9% | 85.5% | 35.2명 |
| 4 | **head_general_m** | 같은 데이터로 YOLO11m | **79.8%** | 82.9% | **11.6명** |
| 비교 | DM-Count (기존 밀도 지도 방법) | - | - | - | 21.1명 |

- 2단계의 MAE가 3단계보다 낮은 것은 헛박스가 놓친 머리를 우연히 메웠기 때문입니다(센 비율 89% vs 86%). 그래서 MAE만 보지 않고 재현율·정밀도를 함께 봅니다.
- 최종 모델의 다른 데이터 결과(모두 학습에 안 씀):
  - CrowdHuman 검증: 재현율 87.1%, MAE 2.0명
  - JHU-CROWD++ 500명 이하: 재현율 64.6%
  - MOT20-02·03·05 인원 오차: 3.1·8.1·21.0명 (DM-Count 8.6·11.1·12.8명)
  - 속도: 46.8 ms/장 (입력 960, RTX 4070)

### 무엇이 효과 있었나 (정밀도를 같게 맞춘 재현율로 비교)

| 효과 큼 | 효과 작음 · 없음 |
|---|---|
| 모델 크기 s → m: 처음 보는 CCTV 인원 오차 35 → 12명 | 입력 960 → 1280: 재현율 +2%p |
| 현장 영상 5배(75 → 375장): 재현율 +7%p | 최신 구조 YOLO26n: +1%p (학습 조건 3가지 모두) |
| 여러 데이터 섞기: 현장만 넣으면 눈높이 사진 재현율 85 → 53%, 섞으면 83% 유지 | P2 탐지층 추가: 16px 미만 머리 재현율 그대로 (사진 확대 타일링은 +8.6%p → 원인은 해상도) |
| 라벨 버그 수정(JHU 머리 중심을 왼쪽 위로 읽음): 재현율 28.7 → 62.2% | 전신+머리 결합, 가짜 정답 자기 학습, COCO 사물로 헛박스 거르기 |

### 통합 시스템 (HT21-03 40초, 최종 모델)

- 정답 머리 재현율 78.5%, 인원 정확도(1 − |오차| ÷ 실제) 평균 92.8%
- 바닥 보정: 횡단보도 줄 간격(약 0.9m)을 2차원 FFT로 424곳에서 재어, 바닥이 눈대중 280㎡가 아니라 **349㎡(±5.7%)**임을 확인 → 밀도 0.8배 보정 (`measure_floor.py`)
- 경보: 행안부 기준으로는 내내 '여유'(최대 ㎡당 2.1명). 기준을 낮춘 시연 기준(㎡당 1·1.67명)에서는 13.4초 주의 → 29.0초 해제
- 이상행동: UMN 패닉 영상 11장면 중 10개 감지(평균 1.4초 뒤), 평소 구간과 평범한 교차로에서 헛경보 0

## 평가 방법

- **MAE (인원 오차, 핵심 지표):** 장면마다 |센 인원 − 정답 인원|의 평균. 군중 세기 연구의 표준 지표
- **정밀도:** 찾은 박스 중 진짜 머리의 비율 (헛박스가 적을수록 높음)
- **재현율:** 정답 머리 중 찾은 비율 (놓친 머리가 적을수록 높음)
- 예측 박스와 정답 박스가 IoU 0.3 이상 겹치면 맞힌 것으로 칩니다. 정답 하나에 박스 하나만 짝짓고, 중복은 헛박스로 셉니다.
- 신뢰도 기준(최종 모델 0.14)은 검증 데이터에서 정하고, 학습에 안 쓴 시험 데이터에서는 재기만 했습니다.

## 데이터셋

모두 비상업 연구용이라 이 저장소에는 이미지·영상·라벨을 넣지 않았습니다.

| 이름 | 쓰임 | 받는 곳 |
|---|---|---|
| CrowdHuman (CC BY-NC 4.0) | 머리 학습 15,000장 · 검증 4,370장 (눈높이 사진) | https://huggingface.co/datasets/sshao0516/CrowdHuman |
| HT21 / CroHD (CC BY-NC-SA 3.0) | 01·02·04 학습, **03 시부야 시험** (위에서 본 군중 영상, 머리 박스) | https://motchallenge.net/data/Head_Tracking_21/ |
| JHU-CROWD++ (비상업) | 500명 이하 학습 1,942장, 시험 1,600장 (초밀집, 머리 점) | https://drive.google.com/drive/folders/1FkdvHyAom1B2aVj6_jZpZPW01sQNiI7n |
| MOT20 (CC BY-NC-SA 3.0) | 처음 보는 장소 시험 (높은 카메라) | https://motchallenge.net/data/MOT20/ |
| UMN Unusual Crowd Activity | 이상행동 시험 (패닉 장면 11개) | https://mha.cs.umn.edu/proj_events.shtml |

## 설치 (Windows, cv_project 폴더에서)

```
py -3.13 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
git clone https://github.com/cvlab-stonybrook/DM-Count refs/DM-Count
gh release download v1.0-final -R kimhyeonjung0105/CrowdFace -D models
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
```

- `gh`가 없으면 [Release 페이지](https://github.com/kimhyeonjung0105/CrowdFace/releases/tag/v1.0-final)에서 `head_general_m.pt`를 받아 `models/`에 넣습니다.
- 마지막 줄로 생긴 `yolo11n.pt`(전신 탐지 X, 발 위치 보정에 씀)를 `models/`로 옮깁니다.
- `refs/DM-Count`는 붐비는 칸에서 밀도 지도로 전환할 때 씁니다. 없으면 실행할 때 `--switch 0`을 붙입니다.

## 사용법

```
python src\crowd_alarm.py data\street.mp4 results\alarm.mp4
```

- 입력은 영상(mp4·avi·mov·mkv), 프레임 사진 폴더, 사진 한 장 모두 됩니다.
- 처음 실행하면 창이 뜹니다.
  - 바닥 위 직사각형의 네 점을 **먼 왼쪽 → 먼 오른쪽 → 가까운 오른쪽 → 가까운 왼쪽** 순서로 클릭하고 Enter를 누릅니다(R = 다시).
  - 터미널에 그 직사각형의 실제 크기(m, 가로·세로)를 입력합니다.
  - 설정은 `<입력>.floor.json`에 저장돼 다음부터 다시 묻지 않습니다.
  - 클릭 대신 숫자로 줘도 됩니다: `--floor x1,y1,x2,y2,x3,y3,x4,y4 --size 10,30`
- 결과
  - `results\alarm.mp4`: 머리 박스, 붐비는 2m 칸 색칠, 오른쪽 글자판(인원·가장 붐빈 칸·경보 단계·위에서 본 바닥 지도)
  - `results\alarm.csv`: 경보 시작·해제 시각, 최대 ㎡당 인원, 구역 안 인원

| 옵션 | 기본 | 뜻 |
|---|---|---|
| `--model` | `head_general_m` | `models/` 안의 머리 가중치 이름 |
| `--conf` | 0.14 | 인원 세기용 신뢰도 기준 |
| `--levels` | `3,5` | 경보 기준(㎡당 명): 행안부 주의 3 · 위험 5. 시연용으로 낮추려면 `1,1.67` |
| `--switch` | 2 | 칸 밀도가 ㎡당 이 값 이상이면 밀도 지도(DM-Count)도 봄. `0`이면 끔 |
| `--no-anomaly` | 켜짐 | 이상행동 보조 경보 끄기 |
| `--imgsz` | 960 | YOLO 입력 크기. 사람이 작게 찍히면 1280 |
| `--foot` | `auto` | 머리 → 발 위치 보정. 바로 위에서 찍은 영상이면 `0` |
| `--max-sec` | - | 앞 N초만 처리 (시험용) |

- 예) HT21-03을 시연 기준으로: `python src\crowd_alarm.py data\ht21\HT21\train\HT21-03\img1 results\demo.mp4 --levels 1,1.67`
- 프레임 폴더 옆에 `gt/gt.txt` 정답이 있으면 화면에 실제 인원·재현율·인원 정확도도 함께 표시합니다.
- 기존 기능 X(전신 탐지)만 보려면: `python src\yolo_person.py in.jpg out.jpg 1920`

### 브라우저 앱 (영상 올리기 화면)

> 그림이 들어간 자세한 사용법: **[docs/사용설명서.md](docs/사용설명서.md)**

```
python src\app.py        → 브라우저가 열림 (http://127.0.0.1:7860)
```

- 왼쪽 메뉴: **메인**(영상 분석) · **설명서**(시스템 설명·사용법·성능·한계)
- 순서: ① 영상 올리기 → ② 첫 장면에서 바닥 네 점 클릭 → ③ 실제 가로·세로(m) → ④ 실행
  - 바닥·길이를 비워 두면 화면 아래쪽 사다리꼴과 가로 10m·세로 20m를 임의로 씁니다. 이때 ㎡당 인원은 참고용입니다.
- 결과 영상(브라우저 재생용 H.264)과 경보 기록 csv가 화면에 나오고, `results/app_results/`에도 저장됩니다.
- 내부에서는 `crowd_alarm.py`를 그대로 호출합니다.

**exe로 만들기 (Windows, 파이썬 없는 PC용)**

```
pip install pyinstaller
pyinstaller packaging\crowdface.spec --noconfirm     → dist\CrowdFace\CrowdFace.exe
```

- `models/head_general_m.pt`, `models/yolo11n.pt`, `refs/DM-Count`가 있어야 빌드됩니다.
- 결과는 **폴더째**(약 3.7GB, GPU용 torch 포함) 배포합니다. `CrowdFace.exe` 옆의 `_internal` 폴더가 있어야 실행됩니다.
- NVIDIA GPU가 있으면 GPU, 없으면 CPU로 자동 실행됩니다. CPU는 약 6배 느려서, 이때는 '앞 10초만 처리'가 기본값입니다.

## 최종 모델 다시 학습하기

데이터를 받은 뒤(위 데이터셋 표) 순서대로 실행합니다. RTX 4070 기준 학습 약 6시간입니다.

```
python src\convert_crowdhuman.py data\crowdhuman\annotation_train.odgt data\crowdhuman\Images train
python src\convert_crowdhuman.py data\crowdhuman\annotation_val.odgt   data\crowdhuman\Images val
python src\make_ignore_variants.py      # 무시 영역을 클래스 1('ignore') 박스로 → data/ign_loss
python src\convert_ht21.py              # HT21 머리 정답 → YOLO 라벨 (03은 시험용이라 뺌)
python src\make_general.py              # 섞은 데이터 → data/general/general.yaml
python src\train_final.py 30 960 2      # → models/head_general_m.pt
```

`train_final.py`의 `masked_loss()`가 무시 영역 손실 빼기(④)입니다. 학습하는 동안만 Ultralytics의 `v8DetectionLoss`를 바꿔 끼워, 무시 영역 안이면서 정답이 없는 앵커의 분류(BCE) 손실을 0으로 만듭니다.

## 폴더 구조

```
cv_project/
├─ src/
│  ├─ app.py                  브라우저 앱 (영상 올리기 → crowd_alarm 실행 → 결과 영상·csv), exe 빌드는 packaging/crowdface.spec
│  ├─ crowd_alarm.py          최종 시스템 (머리 탐지 → 바닥 원근 변환 → 2m 칸 밀도 → 5초 경보)
│  ├─ alarm_addons.py         밀도 지도 전환(DMSwitch) · 이상행동 보조 경보(AnomalyWatch)
│  ├─ homography.py           원근 변환 직접 구현 (점 4쌍 → 연립방정식)
│  ├─ measure_floor.py        횡단보도 줄무늬 FFT로 바닥 실제 크기 보정
│  ├─ foot_calib.py           전신(X)과 짝지어 머리 → 발 위치 배수 자동 보정
│  ├─ head_track.py · abnormal.py · box_track.py   머리 ID 추적 · 속도 · 박스 깜박임 줄이기
│  ├─ crowd_flow.py · hybrid_count.py · fuse_count.py · tune_infer.py · cvio.py   보조 함수
│  ├─ yolo_person.py          기존 기능 X: YOLO 전신 탐지
│  ├─ convert_crowdhuman.py · make_ignore_variants.py · convert_ht21.py · make_general.py   학습 데이터 만들기
│  └─ train_final.py          최종 모델 학습 (무시 영역 손실 빼기)
├─ docs/                      YOLO11 코드·구조 공부 자료 (학습 경로 원문 해설, 모델 구조 그림)
├─ results/                   보고서 PDF 2개
├─ runs/head/head_general_m/  최종 모델 학습 곡선 (results.csv)
└─ requirements.txt
```

## 한계

- 머리가 10px 미만으로 보이는 아주 높거나 먼 카메라, 위에서 본 밤 장면에서는 탐지가 무너집니다.
- 실제 압사 영상은 공개되지 않아, 이상행동은 연출 영상(UMN)으로만 확인했습니다.
- 시연 영상이 실제 위험 기준에 이르지 않아, 실제 기준의 경보 동작은 확인하지 못했습니다.
- 재현율이 약 80%라 놓친 만큼 밀도를 낮게 봅니다. 새 카메라는 그 장소 영상을 몇 분 섞어 학습하면 오릅니다(재현율 70 → 77.5%).

## 참조 코드 · 출처

- [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0): 주 참조 코드. 전신 탐지(`predict`)와 머리 학습(`train`)
- [cvlab-stonybrook/DM-Count](https://github.com/cvlab-stonybrook/DM-Count) (MIT): 비교·전환용 밀도 지도
- Shao 외, *CrowdHuman: A Benchmark for Detecting Human in a Crowd*, arXiv:1805.00123
- Sundararaman 외, *Tracking Pedestrian Heads in Dense Crowd*, CVPR 2021 (HT21/CroHD)
- Wang 외, *Distribution Matching for Crowd Counting*, NeurIPS 2020 (DM-Count)
- 행정안전부 「다중운집인파사고 안전관리 가이드라인」(2024.9), 서울신문 2023-01-13(국과수 분석)
