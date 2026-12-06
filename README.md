# CrowdFace — 머리를 세어 인파 사고를 미리 알린다

강남대학교 컴퓨터비전 미니프로젝트 · 202104183 김현중, 202204201 김태섭

COCO로 학습된 **전신 탐지 YOLO**(기존 기능)를, 같은 학습 코드로 **머리 탐지**를 하도록 직접 학습시켜(추가 기능), 붐비는 CCTV 장면에서도 인원을 세고 ㎡당 밀도로 경보하는 프로젝트입니다.

**코드와 설명은 [`cv_project/`](cv_project/) 폴더에 있습니다 → [README](cv_project/README.md)**

**📖 프로그램 사용 설명서 (그림 포함) → [cv_project/docs/사용설명서.md](cv_project/docs/사용설명서.md)**

| 처음 보는 시부야 CCTV (HT21-03, 한 화면 평균 258명) | 인원 오차 (MAE) | 재현율 |
|---|---|---|
| 전신 YOLO (기존 기능) | 241명 | - |
| 1단계 머리 모델 (head_base) | 71.8명 | 61.0% |
| 기존 밀도 지도 방법 (DM-Count) | 21.1명 | - |
| **최종 머리 모델 (head_general_m)** | **11.6명** | **79.8%** |

- 최종 모델 다운로드: [Release v1.0-final](https://github.com/kimhyeonjung0105/CrowdFace/releases/tag/v1.0-final)
- 개발 과정 전체(실험·평가 스크립트, 중간 결과): [`dev-full` 태그](https://github.com/kimhyeonjung0105/CrowdFace/tree/dev-full)

> 학습·시험 데이터(CrowdHuman, HT21, JHU-CROWD++, MOT20, UMN)는 비상업 연구용이라 이 저장소에 포함하지 않습니다.
