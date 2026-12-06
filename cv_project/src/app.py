"""CrowdFace 앱: 브라우저에 영상을 올리면 머리 인원·㎡당 밀도·경보 영상을 만들어 준다 (crowd_alarm.py를 그대로 씀).

usage:
  python src/app.py            → 브라우저가 열림 (http://127.0.0.1:7860)
  exe판: CrowdFace.exe          → 같은 화면 (packaging/crowdface.spec 으로 빌드)
순서: ① 영상 올리기 → ② 첫 장면에서 바닥 네 점 클릭(먼 왼쪽 → 먼 오른쪽 → 가까운 오른쪽 → 가까운 왼쪽)
      → ③ 그 직사각형의 실제 가로·세로(m) 입력 → ④ 실행 → 결과 영상(브라우저 재생용 H.264)과 경보 기록 csv
결과는 exe 옆(개발 중에는 results/) app_results 폴더에도 남는다.
"""
import sys, time, queue, threading, subprocess, contextlib, importlib, re, pathlib
import numpy as np, cv2
import gradio as gr

FROZEN = getattr(sys, "frozen", False)
# exe판은 src·models·refs를 _internal 폴더(sys._MEIPASS)에 넣어 둠 → crowd_alarm.py 등의 ROOT가 그 폴더가 되도록 같은 구조로 배치
ROOT = pathlib.Path(sys._MEIPASS) if FROZEN else pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
OUTDIR = (pathlib.Path(sys.executable).parent if FROZEN else ROOT / "results") / "app_results"
ORDER = ["먼 왼쪽", "먼 오른쪽", "가까운 오른쪽", "가까운 왼쪽"]
DEFAULT_QUAD = [(0.25, 0.45), (0.75, 0.45), (0.95, 0.95), (0.05, 0.95)]   # 바닥을 안 찍었을 때: 화면 비율 기준 사다리꼴
DEFAULT_SIZE = (10.0, 20.0)                                                  # 길이를 안 넣었을 때 (가로, 세로 m)
LEVELS = {"행정안전부 가이드라인 (주의 3 · 위험 5명/㎡)": "3,5",
          "서울시 (주의 3 · 경계 4 · 심각 5명/㎡)": "3,4,5",
          "시연용 낮춘 기준 (1 · 1.67명/㎡)": "1,1.67"}


def _deps():
    """crowd_alarm 등은 실행 중에 불러오므로, exe로 묶을 때 필요한 패키지를 PyInstaller가 찾도록 여기 적어 둠 (호출 안 함)."""
    import torch, torchvision, ultralytics, scipy.optimize, PIL.ImageFont, imageio_ffmpeg  # noqa: F401


# ---------------- 바닥 네 점 ----------------
def first_frame(video):
    if not video:
        return None, None, [], "영상을 먼저 올려 주세요."
    cap = cv2.VideoCapture(video); ok, fr = cap.read()
    fps = cap.get(cv2.CAP_PROP_FPS) or 30; n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0); cap.release()
    if not ok:
        return None, None, [], "영상을 읽지 못했습니다 (mp4·avi·mov·mkv)."
    rgb = fr[:, :, ::-1].copy()
    return rgb, rgb, [], f"영상 {fr.shape[1]}×{fr.shape[0]}, {n / fps:.1f}초 · 바닥 네 점을 클릭하세요: 1. {ORDER[0]}"


def draw_pts(base, pts):
    img = base.copy(); s = max(2, img.shape[1] // 400)
    for i, (x, y) in enumerate(pts):
        cv2.circle(img, (int(x), int(y)), 4 * s, (255, 230, 0), -1)
        cv2.putText(img, str(i + 1), (int(x) + 5 * s, int(y) - 5 * s), 0, 0.5 * s, (255, 230, 0), s)
    if len(pts) > 1:
        cv2.polylines(img, [np.int32(pts)], len(pts) == 4, (255, 230, 0), s)
    return img


def click(base, pts, evt: gr.SelectData):
    if base is None:
        return gr.update(), pts, "영상을 먼저 올려 주세요."
    if len(pts) >= 4:
        return gr.update(), pts, "이미 네 점을 찍었습니다. 다시 하려면 [점 다시 찍기]."
    pts = pts + [tuple(evt.index)]
    msg = f"{len(pts)}. {ORDER[len(pts) - 1]} = {pts[-1]}" + (f" · 다음: {len(pts) + 1}. {ORDER[len(pts)]}" if len(pts) < 4
                                                           else " · 완료! 가로(1→2)·세로(2→3) 길이를 넣고 실행하세요.")
    return draw_pts(base, pts), pts, msg


def reset(base):
    return (None if base is None else base.copy()), [], f"바닥 네 점을 클릭하세요: 1. {ORDER[0]}"


# ---------------- 실행 ----------------
class _Pipe:
    """작업 스레드의 print 출력만 줄 단위로 큐에 넘김 (진행률·기록 표시용). 다른 스레드 출력은 원래 화면으로.
    (sys.stdout 전체를 바꾸면 메인 스레드 출력까지 큐로 들어가 되먹임 → 메모리가 끝없이 늘어남)"""
    def __init__(self, q, orig): self.q, self.orig, self.buf, self.tid = q, orig, "", threading.get_ident()
    def write(self, s):
        if threading.get_ident() != self.tid:
            return self.orig.write(s) if self.orig else len(s)
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1); self.q.put(line)
        return len(s)
    def flush(self):
        if self.orig and threading.get_ident() != self.tid:
            self.orig.flush()


def to_h264(src, dst):
    """OpenCV mp4v → 브라우저에서 재생되는 H.264 (imageio-ffmpeg에 들어 있는 ffmpeg 사용)"""
    import imageio_ffmpeg
    r = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-i", str(src), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(dst)],
                       capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return r.returncode == 0


def _num(x):
    try:
        return float(str(x).strip().replace("m", "")) if x not in (None, "") else None
    except ValueError:
        return None


def run(video, pts, w, d, level, max_sec, anomaly, switch, progress=gr.Progress()):
    if not video:
        raise gr.Error("영상을 먼저 올려 주세요.")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^\w가-힣-]", "_", pathlib.Path(video).stem)[:40]
    raw = OUTDIR / f"{stem}_{time.strftime('%m%d_%H%M%S')}_raw.mp4"
    out = raw.with_name(raw.name.replace("_raw.mp4", ".mp4"))
    cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    total = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / fps; cap.release()
    notes = []
    w, d = _num(w), _num(d)                                         # 글자 칸 → 숫자 (비었거나 숫자가 아니면 None)
    if len(pts) != 4:      # 바닥을 안 찍으면 화면 아래쪽 사다리꼴을 임의로 씀 (밀도 ㎡ 값은 참고용)
        pts = [(W * x, H * y) for x, y in DEFAULT_QUAD]
        notes.append(f"바닥 네 점을 찍지 않아 화면 아래쪽 사다리꼴(임의)을 썼습니다.")
    if not (w and w > 0):
        w = DEFAULT_SIZE[0]; notes.append(f"가로 길이가 없어 임의 값 {w:g}m를 썼습니다.")
    if not (d and d > 0):
        d = DEFAULT_SIZE[1]; notes.append(f"세로 길이가 없어 임의 값 {d:g}m를 썼습니다.")
    if notes:
        notes.append("→ 인원 수는 그대로 맞지만, ㎡당 인원·경보 단계는 실제 바닥 크기와 달라 참고용입니다.")
        gr.Warning(" ".join(notes[:-1]) + " ㎡당 인원은 참고용입니다.")
    if max_sec and max_sec > 0:
        total = min(total, max_sec)
    argv = ["crowd_alarm", video, str(raw), "--floor", ",".join(f"{v:.1f}" for p in pts for v in p),
            "--size", f"{w:g},{d:g}", "--levels", LEVELS[level], "--switch", "2" if switch else "0",
            "--base", f"{10.0 if total >= 20 else max(3.0, total / 2):.1f}"]   # 이상행동 '평소' 구간 10초 (짧은 영상만 앞 절반)
    if max_sec and max_sec > 0:
        argv += ["--max-sec", f"{max_sec:g}"]
    if not anomaly:
        argv += ["--no-anomaly"]

    q, log, err = queue.Queue(), [], []
    def work():
        try:
            ca = importlib.import_module("crowd_alarm")
            sys.argv = argv
            with contextlib.redirect_stdout(_Pipe(q, sys.stdout)):
                ca.main()
        except SystemExit as e:
            err.append(str(e))
        except Exception as e:
            import traceback; err.append(f"{e}\n{traceback.format_exc()}")
        q.put(None)
    progress(0, desc="모델 불러오는 중 (처음엔 수십 초)")
    th = threading.Thread(target=work, daemon=True); th.start()
    while True:
        line = q.get()
        if line is None:
            break
        log.append(line)
        m = re.match(r"\s*([\d.]+)초 처리 중", line)
        if m and total > 0:
            progress(min(0.99, float(m.group(1)) / total), desc=line.strip())
        elif line.strip():
            progress(None, desc=line.strip()[:80])
    if err or not raw.exists():
        raise gr.Error("처리 실패: " + (err[0][:500] if err else "결과 영상이 만들어지지 않았습니다"))
    progress(0.99, desc="브라우저 재생용으로 변환 중")
    final = out if to_h264(raw, out) else raw
    if final == out:
        raw.unlink(missing_ok=True)
    csv = raw.with_suffix(".csv")
    if csv.exists():
        csv = csv.rename(out.with_suffix(".csv"))
    log = [f"※ {n}" for n in notes] + log + [f"\n저장 폴더: {OUTDIR}"]
    return str(final), (str(csv) if csv.exists() else None), "\n".join(log)


# ---------------- 화면 ----------------
def device_note():
    """GPU가 없으면 CPU로 자동 실행 (같은 exe). CPU는 느리므로 화면에 알림"""
    import torch
    if torch.cuda.is_available():
        return True, f"실행 장치: **GPU** ({torch.cuda.get_device_name(0)})"
    return False, ("실행 장치: **CPU** (NVIDIA GPU 없음) — 영상 1초 처리에 수십 초 걸릴 수 있어요. "
                   "'앞부분만 처리'로 짧게 먼저 해 보세요.")


MANUAL_DIR = ROOT / "docs"                     # exe판은 _internal/docs (packaging/crowdface.spec에서 같이 넣음)


def manual_md():
    """docs/사용설명서.md를 읽어 그림 경로를 앱이 보여 줄 수 있는 주소로 바꿈 (그림 폴더는 allowed_paths에 등록)"""
    import urllib.parse
    f = MANUAL_DIR / "사용설명서.md"
    if not f.exists():
        return "사용 설명서 파일(docs/사용설명서.md)을 찾지 못했습니다."
    md = f.read_text(encoding="utf-8")
    fig = (MANUAL_DIR / "figs/manual").as_posix()
    return re.sub(r"\]\(figs/manual/([^)]+)\)",
                  lambda m: "](/gradio_api/file=" + urllib.parse.quote(f"{fig}/{m.group(1)}") + ")", md)


GUIDE = """
# 시스템 설명

## 1. 무엇을 하는 프로그램인가
- **목표**: 높은 곳에 고정한 CCTV 영상에서 사람 **머리**를 찾아 인원을 세고, 바닥 넓이로 나눠 **㎡당 인원**을 구해 인파 사고 위험을 미리 알립니다.
- **동기**: 2022년 이태원 참사 골목은 ㎡당 7.7~10.7명(국과수 분석)까지 밀집했습니다. 붐빌수록 몸이 서로 가려져 사람 눈으로도, 전신 탐지로도 세기 어렵습니다.
- **기존 기능 X → 추가 기능 Y**

| | 내용 |
|---|---|
| X (기존) | COCO로 학습된 YOLO11 **전신** 탐지 (코드 수정 없음) |
| Y① 머리 탐지 | 같은 Ultralytics YOLO 학습 코드로 **머리**를 직접 학습 (CrowdHuman·HT21·JHU-CROWD++, YOLO11m) |
| Y② 밀도·경보 | 바닥 네 점 원근 변환(호모그래피 직접 구현) → 2m×2m 칸별 ㎡당 인원 → 같은 단계 5초 지속 시 경보 |
| 보조 | 빽빽한 칸은 밀도 지도(DM-Count)와 비교 · 머리 추적으로 이상행동(빠른 움직임·흩어짐) 보조 경보 |

## 2. 처리 순서 (한 프레임)
1. **머리 탐지**: 직접 학습한 YOLO11m 머리 모델(신뢰도 기준 0.14, 입력 960) → 머리 박스
2. **박스 깜박임 줄이기**: 앞 프레임과 같은 자리(IoU 0.3 이상)에 3프레임 이어진 박스만 인정, 잠깐 놓친 박스는 2프레임 유지
3. **발 위치**: 머리 박스 아래로 '머리 높이 × k' (k는 전신 YOLO와 짝지어 카메라마다 자동 보정)
4. **원근 변환**: 발 위치(화면 픽셀) → 바닥 좌표(m)
5. **칸별 밀도**: 2m 칸마다 인원 ÷ 칸 넓이 → 1초 평균
6. **경보**: 가장 붐빈 칸이 같은 단계 이상으로 **5초** 이어지면 경보, 시작·해제 시각을 csv로 기록
7. **이상행동 (보조)**: 머리 ID 추적(직접 구현)으로 사람별 바닥 위 속도(지난 2초)를 구하고, 처음 10초를 '평소'로 삼아
   평균 속도 또는 3초 안 사람 수 감소가 평소보다 크게 벗어나면(z점수 8.5 이상이 0.5초) 경보 · 평소보다 훨씬 빠른 사람은 빨간 박스

## 3. 사용 방법
1. **영상 올리기**: mp4·avi·mov·mkv. 높은 곳에 고정된 카메라 영상이 가장 잘 맞습니다.
2. **바닥 네 점 클릭**: 실제로 **직사각형**인 바닥(횡단보도·보도블록·광장 구역)의 꼭짓점을
   먼 왼쪽 → 먼 오른쪽 → 가까운 오른쪽 → 가까운 왼쪽 순서로 클릭합니다. 화면에서는 사다리꼴로 보이는 게 정상입니다.
3. **가로·세로 길이(m)**: 가로 = 1→2번 점 실제 길이, 세로 = 2→3번 점 실제 길이.
   - 크기를 아는 것으로 정합니다: 횡단보도 줄+간격 ≈ 0.9m, 차선 폭 ≈ 3m, 타일 개수 × 한 장 크기, 지도 앱 거리 재기
   - 예: 시부야 시험 영상(HT21-03)은 가로 10, 세로 30
   - **비워 두면** 화면 아래쪽 사다리꼴과 가로 10m·세로 20m를 임의로 씁니다. 인원 수는 그대로지만 ㎡당 인원·경보 단계는 참고용입니다.
4. **실행**: 결과 영상과 경보 기록(csv)이 아래에 나오고, 프로그램 폴더의 `app_results`에도 저장됩니다.

## 4. 결과 화면 읽는 법
- **머리 박스**: 찾은 머리 하나 = 한 사람
- **바닥 구역**: 바깥선 = 분석 구역, 색칠된 칸 = 붐비는 2m 칸 (사람이 가린 곳은 흐리게)
- **글자판**: 구역 안 인원 · 가장 붐빈 칸의 ㎡당 인원 · 현재 단계 · 경보 상태
- **위에서 본 바닥 지도**: 칸 색 + 발 위치 점
- **이상행동**: 울릴 때만 분홍 띠로 표시 (집단 빠른 움직임 / 흩어짐), 뛰는 사람은 빨간 박스
- **csv**: 시각(초) · 경보(주의/위험/해제) · 최대 ㎡당 인원 · 구역 안 인원

## 5. 위험 단계 기준
| 선택 | 단계 | 출처 |
|---|---|---|
| 행정안전부 (기본) | 여유 < 3 · **주의 ≥ 3** · **위험 ≥ 5** 명/㎡ | 「다중운집인파사고 안전관리 가이드라인」(2024.9) 실외 수용능력 |
| 서울시 | 주의 3 · 경계 4 · 심각 5 명/㎡ | 서울시 인파감지 CCTV 운영 기준 (2023.10) |
| 시연용 | 1 · 1.67 명/㎡ | 시험 영상이 실제 기준에 못 미칠 때 경보 동작을 보이기 위한 낮춘 기준 |

## 6. 성능 (학습에 쓰지 않은 시부야 CCTV, HT21-03, 화면당 평균 258명)
| 방법 | 인원 오차 MAE (명) | 재현율 | 정밀도 |
|---|---|---|---|
| 전신 YOLO (기존 X) | 241 | - | - |
| 1단계 머리 모델 (head_base, YOLO11n) | 71.8 | 61.0% | 84.7% |
| 기존 밀도 지도 방법 (DM-Count) | 21.1 | - | - |
| **최종 머리 모델 (head_general_m, YOLO11m)** | **11.6** | **79.8%** | **82.9%** |

- MAE = 프레임마다 |센 인원 − 정답 인원|의 평균. 재현율·정밀도는 박스 위치까지 맞힌 경우(IoU 0.3 이상, 1:1 짝)만 셈.
- 신뢰도 기준 0.14는 검증 데이터(CrowdHuman val)에서 '센 합 = 실제 합'이 되도록 정했고, 시험 영상에서는 그대로 썼습니다.
- 속도: RTX 4070에서 한 장 약 47ms (머리 탐지만). CPU는 수 배 느립니다.

## 7. 개선 과정 요약
1. **head_base**: CrowdHuman 머리 라벨 직접 변환(.odgt → YOLO), YOLO11n, 무시 영역은 회색 칠하기
2. **head_ign**: 무시 영역을 지우지 않고 **분류 손실에서만 제외**하는 기능을 직접 구현 (Ultralytics loss 수정)
3. **head_general**: 위에서 본 CCTV(HT21)·초밀집(JHU-CROWD++) 데이터 추가, YOLO11s
4. **head_general_m**: 모델 크기 s → m — 처음 보는 장소 재현율 +6%p, 인원 오차 35 → 11.6

## 8. 한계
- ㎡당 인원은 **바닥 길이 입력이 정확해야** 맞습니다 (시부야 영상은 횡단보도 줄무늬로 재서 넓이 오차 ±5.7%).
- 사진당 500명이 넘는 초밀집(머리가 겹침)에서는 머리 탐지보다 밀도 지도가 정확합니다 → 빽빽한 칸은 밀도 지도도 함께 봅니다.
- 이상행동 경보는 연출된 패닉 영상(UMN, 11장면 중 10개 감지)으로만 검증했습니다. 실제 압사 상황 검증은 못 했고, 흩어진 것과 탐지를 놓친 것을 구분하지 못합니다.
- 눈높이 거리 영상보다 **높은 곳 CCTV**를 대상으로 만들었습니다.
- 머리 모델은 비상업 연구용 데이터로 학습했으므로 비상업·교육용으로만 씁니다.

---
강남대학교 컴퓨터비전 미니프로젝트 · 202104183 김현중 · 202204201 김태섭 · 소스 https://github.com/kimhyeonjung0105/CrowdFace
"""


def build():
    gpu, note = device_note()
    with gr.Blocks(title="CrowdFace") as demo:
        with gr.Sidebar(label="메뉴", width=220):
            gr.Markdown("### CrowdFace")
            b_main = gr.Button("🏠 메인 (영상 분석)", variant="primary")
            b_manual = gr.Button("📖 사용 설명서", variant="secondary")
            b_guide = gr.Button("🔬 시스템 설명", variant="secondary")
            gr.Markdown(note.replace("실행 장치: ", "실행 장치<br>"))

        with gr.Column(visible=True) as main_page:
            gr.Markdown("# CrowdFace — 머리를 세어 인파 사고를 미리 알린다\n"
                        "높은 곳에 고정한 CCTV 영상을 올리면, 직접 학습한 머리 탐지 모델(YOLO11m)로 인원을 세고 "
                        "바닥 2m 칸마다 ㎡당 인원을 구해 같은 단계가 5초 이어지면 경보합니다. "
                        "처음이면 왼쪽 메뉴의 **사용 설명서**를 먼저 보세요.")
            base, pts = gr.State(None), gr.State([])
            with gr.Row():
                with gr.Column(scale=1):
                    # gr.Video는 브라우저가 재생 못 하는 형식(mp4v·avi 등)이면 'Video not playable'로 값을 지움 → 파일로 받음
                    video = gr.File(label="① 영상 올리기 (mp4·avi·mov·mkv)", file_types=[".mp4", ".avi", ".mov", ".mkv"],
                                    type="filepath", height=140)
                    with gr.Row():
                        w = gr.Textbox(label="③ 가로 길이 1→2 (m)", placeholder="예: 10  (비우면 10)",
                                       info="1번→2번 점의 실제 길이")
                        d = gr.Textbox(label="③ 세로 길이 2→3 (m)", placeholder="예: 30  (비우면 20)",
                                       info="2번→3번 점의 실제 길이")
                    level = gr.Dropdown(list(LEVELS), value=list(LEVELS)[0], label="위험 단계 기준",
                                        info="㎡당 몇 명부터 경보할지")
                    max_sec = gr.Number(label="앞부분만 처리 (초)", value=0 if gpu else 10, minimum=0,
                                        info="0 = 영상 전체. 긴 영상은 10~20초로 먼저 시험")
                    with gr.Row():
                        anomaly = gr.Checkbox(value=True, label="이상행동 보조 경보 (빠른 움직임·흩어짐)")
                        switch = gr.Checkbox(value=True, label="빽빽한 칸은 밀도 지도(DM-Count)도 사용")
                    go = gr.Button("④ 실행", variant="primary")
                with gr.Column(scale=2):
                    img = gr.Image(label="② 바닥 네 점 클릭: 먼 왼쪽 → 먼 오른쪽 → 가까운 오른쪽 → 가까운 왼쪽 (안 찍으면 임의 구역)",
                                   interactive=False, type="numpy")
                    with gr.Row():
                        msg = gr.Markdown("영상을 올리면 첫 장면이 여기 나옵니다.")
                        again = gr.Button("점 다시 찍기", size="sm")
            gr.Markdown("## 결과")
            with gr.Row():
                res = gr.Video(label="결과 영상", scale=2)
                with gr.Column(scale=1):
                    csvf = gr.File(label="경보 기록 (csv)")
                    log = gr.Textbox(label="처리 기록", lines=12, max_lines=20)

        with gr.Column(visible=False) as manual_page:
            gr.Markdown(manual_md())
        with gr.Column(visible=False) as guide_page:
            gr.Markdown(GUIDE)

        pages, btns = [main_page, manual_page, guide_page], [b_main, b_manual, b_guide]
        def show(k):
            return [gr.update(visible=i == k) for i in range(3)] + [gr.update(variant="primary" if i == k else "secondary") for i in range(3)]
        for k, btn in enumerate(btns):
            btn.click(lambda k=k: show(k), None, pages + btns)
        video.change(first_frame, video, [img, base, pts, msg])
        img.select(click, [base, pts], [img, pts, msg])
        again.click(reset, base, [img, pts, msg])
        go.click(run, [video, pts, w, d, level, max_sec, anomaly, switch], [res, csvf, log])
    return demo


if __name__ == "__main__":
    OUTDIR.mkdir(parents=True, exist_ok=True)
    if "--selftest" in sys.argv:          # 점검용: CrowdFace.exe --selftest <영상> x1,y1,...,x4,y4 가로,세로 [초]
        v, fl, sz = sys.argv[sys.argv.index("--selftest") + 1: sys.argv.index("--selftest") + 4]
        sec = float(sys.argv[sys.argv.index("--selftest") + 4]) if len(sys.argv) > sys.argv.index("--selftest") + 4 else 3
        p = [float(x) for x in fl.split(",")] if fl != "-" else []; w_, d_ = map(float, sz.split(",")) if sz != "-" else (None, None)
        r = run(v, list(zip(p[0::2], p[1::2])), w_, d_, list(LEVELS)[0], sec, True, True, progress=lambda *a, **k: None)
        print(r[2]); print("SELFTEST OK", r[0], r[1]); sys.exit(0)
    print("CrowdFace 앱을 시작합니다. 브라우저가 열리지 않으면 http://127.0.0.1:7860 을 여세요. (이 창을 닫으면 종료)")
    build().queue().launch(server_name="127.0.0.1", inbrowser="--no-browser" not in sys.argv, allowed_paths=[str(OUTDIR), str(MANUAL_DIR / "figs")])
