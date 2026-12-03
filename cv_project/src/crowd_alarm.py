"""CrowdFace 최종 시연: 우리가 학습한 머리 YOLO + 바닥 4점 원근 변환 + 2m 칸 밀도 + 5초 경보.

usage:
  python src/crowd_alarm.py <입력 사진|영상|프레임 사진 폴더> <출력 사진|영상> [옵션]
  예) python src/crowd_alarm.py data/street.mp4 results/alarm.mp4
      python src/crowd_alarm.py in.jpg out.jpg --floor 330,470,1380,470,2300,1271,-600,1271 --size 12,20
옵션
  --floor x1,y1,...,x4,y4  바닥 위 직사각형의 네 꼭짓점(사진 좌표). 순서: 먼 왼쪽 → 먼 오른쪽 → 가까운 오른쪽 → 가까운 왼쪽
  --size 가로,세로          그 직사각형의 실제 크기(m). 가로 = 1→2 변, 세로 = 2→3 변
                            둘 다 없으면 창이 떠서 바닥 네 점을 클릭하고, 크기는 터미널에 입력 → <입력>.floor.json 에 저장해 다음부터 재사용
  --model head_general_m    models/ 안의 머리 가중치 이름 (기본: 처음 보는 곳에서 가장 좋은 YOLO11m 일반 모델, 2026-11-29)
  --switch 2                칸의 머리 탐지 밀도가 ㎡당 이 값 이상이면 그 칸은 밀도 지도(DM-Count)도 같이 봄 (0이면 끔)
  --no-anomaly              평소 대비 이상행동 감시(머리 추적 → 속도·흩어짐, 처음 10초 = 평소) 끄기
  (자동) 프레임 폴더 옆에 정답(gt/gt.txt, HT21 형식)이 있으면 화면에 실제 인원·탐지 인원·탐지율·인원 정확도를 같이 표시
  --imgsz 960               YOLO 입력 크기 (학습 크기 960, 사람이 작게 찍히면 1280 이상)
  --foot auto               머리 → 발 위치 보정(머리 박스 높이의 몇 배 아래가 발인지). 기본 auto: 전신 YOLO(X)로
                            발까지 보이는 사람을 찾아 이 카메라·이 머리 모델 기준 배수를 잰다(foot_calib.py).
                            숫자를 주면 그 값(예전 가정 6), 바로 위에서 찍으면 0
  --max-sec N               영상 앞부분 N초만 처리 (시험용)
  --levels 3,5              위험 단계 기준(㎡당 명). 기본 = 행정안전부 다중운집인파사고 안전관리 가이드라인('24.9)
                            실외 수용능력 '주의 3~4인 · 위험 5인'. 숫자 3개면 서울시 방식(예: 3,4,5 → 주의·경계·심각).
                            실제 영상이 기준에 못 미칠 때 경보 동작을 보이려면 낮춘 기준(예: 1,1.67)을 쓰고 '시연용 기준'으로 표시

기존 crowd_final.py와 무엇이 다른가 (추가 기능 Y①·Y② 적용)
  1) 머리: P2PNet(남의 공개 모델) → 우리가 CrowdHuman으로 직접 학습한 head_base.pt
  2) 바닥 넓이: 사람 키 1.65m·화각 60° 가정 → 바닥 네 점 원근 변환(호모그래피)으로 실제 m 단위 계산
  3) 경보: 사진 한 장의 단계 → 영상에서 같은 단계 이상이 5초 이어질 때 경보, 시각·인원 CSV 기록
"""
import os, sys, json, csv, argparse, pathlib as _pl
from collections import deque
import numpy as np, cv2
from cvio import imread, imwrite   # 한글 경로에서도 되는 사진 읽기·쓰기 (cv2.imread/imwrite 대신)
from PIL import Image, ImageDraw, ImageFont
ROOT = _pl.Path(__file__).resolve().parent.parent
from ultralytics import YOLO

CELL = 2.0                                     # 칸 한 변 2m (계획서 기준)
LEVELS = [(5, "심각", (220, 40, 40)), (4, "경계", (255, 140, 0)), (3, "주의", (240, 200, 0))]   # ㎡당 인원, 서울시 기준
SEOUL = (3, 4, 5)
LEVEL_NOTE = ["기준: 서울시 인파 관리 (㎡당 3·4·5명)"]


# 위험 단계 기준 두 가지 (숫자 개수로 구분: 2개 = 행정안전부, 3개 = 서울시)
#  - 행정안전부 「다중운집인파사고 안전관리 가이드라인」(2024.9, 이태원 참사 이후 제정) 1쪽 '수용능력', 실외 공간:
#      (여유) 2인/㎡, (주의) 3인~4인/㎡, (위험) 5인/㎡   ※ 실내는 2인/㎡. 1인 0.46㎡ 할당 권장(미국 NFPA 101)
#      같은 쪽 인용(이태원 참사 수사 결과, Fruin 1993): ㎡당 7명 정도면 군중이 유체 덩어리처럼 움직임
#    → 주의 ≥ 3, 위험 ≥ 5. 2~3명 사이는 가이드라인에 단계가 없어 '여유'로 둠(주의 하한 3 미만).
#  - 서울시 인파감지 CCTV 운영(서울시 미디어허브 2023-10-25): 주의 3 · 경계 4 · 심각 5명/㎡
MOIS = (3, 5)
PROTOCOLS = {2: (["주의", "위험"], "여유", ["기준: 행정안전부 다중운집인파사고", "안전관리 가이드라인('24.9) 실외 수용능력",
                                         "참고: ㎡당 7명 = 군중 유체화(이태원 수사)"]),
             3: (["주의", "경계", "심각"], "정상", ["기준: 서울시 인파 관리 (㎡당 3·4·5명)"])}
COLORS = {"주의": (240, 200, 0), "경계": (255, 140, 0), "심각": (220, 40, 40), "위험": (220, 40, 40)}


def set_levels(ths):
    """위험 단계 기준 바꾸기. 숫자 2개 = 행정안전부(주의·위험), 3개 = 서울시(주의·경계·심각).
    공식 값(3·5 또는 3·4·5)이 아니면 '시연용 기준'으로 표시: 실제 영상이 기준에 못 미쳐 경보 동작을 보여 줄 수 없을 때만 낮춰 씀."""
    global NORMAL
    t = sorted(ths)
    names, normal, note = PROTOCOLS[len(t)]
    LEVELS[:] = [(th, nm, COLORS[nm]) for th, nm in zip(t, names)][::-1]
    NORMAL = (0, normal, (60, 170, 90))
    if tuple(t) in (MOIS, SEOUL):
        LEVEL_NOTE[:] = note
    else:
        real = "행정안전부 주의 3 · 위험 5명" if len(t) == 2 else "서울시 3·4·5명"
        LEVEL_NOTE[:] = [f"시연용 기준 (㎡당 {'·'.join(f'{x:g}' for x in t)}명)", f"실제 기준: {real}"]
NORMAL = (0, "정상", (60, 170, 90))
HOLD = 5.0                                     # 같은 단계 이상이 몇 초 이어지면 경보
COUNT_CONF = 0.14                              # 인원 세기용 신뢰도 기준 (head_general_m을 CrowdHuman 검증에서 '센 합 = 실제 합'으로 맞춘 값, head_base는 0.15)
MIN_AREA = 2.0                                # 이보다 좁은 가장자리 칸은 계산 안 함 (작은 칸은 한두 명만 있어도 가짜 고밀도)


def font(bold):
    for p in (["C:/Windows/Fonts/malgunbd.ttf"] if bold else []) + ["C:/Windows/Fonts/malgun.ttf",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-%s.ttc" % ("Bold" if bold else "Regular")]:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("한글 글꼴(맑은 고딕)을 찾지 못했습니다")
FB, FR = font(True), font(False)
F = lambda s: ImageFont.truetype(FB, s)
R = lambda s: ImageFont.truetype(FR, s)


def level_of(d):
    """㎡당 인원 → (기준, 이름, 색)"""
    return next((lv for lv in LEVELS if d >= lv[0]), NORMAL)


# ---------------- 바닥 설정 (원근 변환) ----------------
def ask_floor(frame, cfg_path):
    """창에서 바닥 네 점을 클릭받고 실제 크기를 입력받아 저장"""
    pts, win = [], "바닥 네 점 클릭: 먼 왼쪽 > 먼 오른쪽 > 가까운 오른쪽 > 가까운 왼쪽 (Enter 완료, R 다시)"
    scale = min(1.0, 1400 / frame.shape[1])
    def on_click(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x / scale, y / scale))
    cv2.namedWindow(win); cv2.setMouseCallback(win, on_click)
    while True:
        v = cv2.resize(frame, None, fx=scale, fy=scale)
        for i, p in enumerate(pts):
            cv2.circle(v, (int(p[0] * scale), int(p[1] * scale)), 6, (0, 255, 255), -1)
            cv2.putText(v, str(i + 1), (int(p[0] * scale) + 8, int(p[1] * scale) - 8), 0, 0.8, (0, 255, 255), 2)
        if len(pts) > 1:
            cv2.polylines(v, [(np.array(pts) * scale).astype(np.int32)], len(pts) == 4, (0, 255, 255), 2)
        cv2.imshow(win, v); k = cv2.waitKey(30)
        if k in (ord("r"), ord("R")):
            pts.clear()
        if k == 13 and len(pts) == 4:
            break
    cv2.destroyAllWindows()
    w = float(input("1→2 변의 실제 길이(m): ")); d = float(input("2→3 변의 실제 길이(m): "))
    cfg = {"floor": [list(map(float, p)) for p in pts], "size": [w, d]}
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    print("저장:", cfg_path)
    return cfg


from homography import find_homography, apply_homography   # 원근 변환 직접 구현 (cv2.getPerspectiveTransform 대신)


class Floor:
    """사진 좌표 ↔ 바닥 좌표(m). 바닥은 평면이므로 네 점 대응만으로 원근 변환 행렬(호모그래피) 3×3이 정해진다."""
    def __init__(self, pts, size):
        self.w, self.d = size
        self.quad = np.float32(pts)
        world = np.float32([[0, 0], [self.w, 0], [self.w, self.d], [0, self.d]])
        self.H = find_homography(self.quad, world)                    # 사진 → 바닥(m). 직접 구현(src/homography.py), OpenCV와 같은 답
        self.Hi = np.linalg.inv(self.H)                                # 바닥(m) → 사진 (칸 그리기용)
        nx, ny = int(np.ceil(self.w / CELL - 1e-6)), int(np.ceil(self.d / CELL - 1e-6))
        self.cells = []                                                # (i, j, 넓이㎡, 사진 위 꼭짓점 4개)
        for i in range(nx):
            for j in range(ny):
                x0, y0 = i * CELL, j * CELL
                x1, y1 = min(x0 + CELL, self.w), min(y0 + CELL, self.d)
                area = (x1 - x0) * (y1 - y0)
                if area < MIN_AREA:
                    continue
                c = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
                self.cells.append((i, j, area, apply_homography(self.Hi, c).astype(np.float32)))

    def to_floor(self, xy):
        if len(xy) == 0:
            return np.zeros((0, 2), np.float32)
        return apply_homography(self.H, xy)

    def density(self, feet):
        """발 위치(사진 좌표) → 칸별 ㎡당 인원, 구역 안 인원"""
        g = self.to_floor(feet)
        inside = (g[:, 0] >= 0) & (g[:, 0] < self.w) & (g[:, 1] >= 0) & (g[:, 1] < self.d)
        cnt = {}
        for x, y in g[inside]:
            k = (int(x // CELL), int(y // CELL)); cnt[k] = cnt.get(k, 0) + 1
        return [(cnt.get((i, j), 0) / a, cnt.get((i, j), 0), poly) for i, j, a, poly in self.cells], int(inside.sum())


# ---------------- 경보 (시간 조건) ----------------
class Smoother:
    """칸별 ㎡당 인원을 최근 SMOOTH초 평균. 2m 칸은 한 명 차이가 ㎡당 0.25명이라, 프레임마다 한두 명을 놓치거나
    사람이 칸 경계를 넘나들면 값이 크게 출렁인다. 그러면 '5초 연속' 조건이 계속 초기화돼 경보가 안 울린다."""
    def __init__(self, n):
        self.buf = deque(maxlen=max(1, int(n)))

    def __call__(self, dens):
        self.buf.append(np.asarray(dens, float))
        return np.mean(self.buf, axis=0)


SMOOTH = 1.0   # 초


class Alarm:
    """단계마다 '그 단계 이상'이 시작된 시각을 기억 → HOLD초 이상 이어진 가장 높은 단계가 경보.
    한 프레임만 튀는 값으로 경보가 울리거나, 경계↔심각을 오가며 시간이 초기화되는 것을 막는다."""
    def __init__(self, log_path=None):
        self.since = {th: None for th, *_ in LEVELS}
        self.active = None; self.rows = []; self.log_path = log_path

    def update(self, t, maxd, n):
        for th, *_ in LEVELS:
            if maxd >= th:
                self.since[th] = t if self.since[th] is None else self.since[th]
            else:
                self.since[th] = None
        on = next((lv for lv in LEVELS if self.since[lv[0]] is not None and t - self.since[lv[0]] >= HOLD), None)
        if (on and on[1]) != (self.active and self.active[1]):           # 경보 단계가 바뀐 순간만 기록
            self.rows.append([f"{t:.1f}", on[1] if on else "해제", f"{maxd:.2f}", n])
            print(f"  {t:6.1f}초  경보 {'→ ' + on[1] if on else '해제'}  (최대 ㎡당 {maxd:.2f}명, 구역 안 {n}명)")
        self.active = on
        cur = level_of(maxd)
        held = t - self.since[cur[0]] if cur[0] and self.since[cur[0]] is not None else 0.0
        return on, cur, held

    def save(self):
        if self.log_path:
            with open(self.log_path, "w", newline="", encoding="utf-8-sig") as f:      # 엑셀에서 한글이 안 깨지게 BOM
                w = csv.writer(f); w.writerow(["시각(초)", "경보", "최대 ㎡당 인원", "구역 안 인원"]); w.writerows(self.rows)
            print("경보 기록:", self.log_path, f"({len(self.rows)}건)")


# ---------------- 한 프레임 처리·그리기 ----------------
PANEL = 380


def process(frame, model, floor, args, tracker=None):
    # max_det: Ultralytics 기본은 한 장에 300개까지 → 초밀집 장면(정답 338명 프레임도 있음)에서 잘리므로 늘림
    # 신뢰도 0.05까지 받아 두고(이상행동 추적이 '기준 바로 아래' 박스로도 사람을 이어 감), 인원·밀도에는 기준(args.conf) 이상만 씀
    r = model.predict(frame, imgsz=args.imgsz, conf=min(0.05, args.conf), max_det=1000, device=args.device, verbose=False)[0]
    dets = np.c_[r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()]
    args._dets = dets
    b = dets[dets[:, 4] >= args.conf, :4]
    if tracker is not None:          # 영상: 3프레임 이어진 박스만 + 2프레임 유지 → 깜박임·번쩍 헛박스 제거 (box_track.py)
        b = tracker.update(b)
    # 바닥 원근 변환은 '바닥 위의 점'에만 맞다 → 머리 대신 발 위치를 쓴다.
    # 발은 가려져 안 보이므로 머리 박스 아래로 (머리 높이 × foot)만큼 내려 추정 (사람 키 ≈ 머리 7개).
    feet = np.stack([(b[:, 0] + b[:, 2]) / 2, b[:, 3] + args.foot * (b[:, 3] - b[:, 1])], 1) if len(b) else np.zeros((0, 2))
    cells, n_in = floor.density(feet)
    return b, cells, n_in


def build_background(cap, n=60):
    """영상에서 고르게 n장을 뽑아 화소마다 중앙값 → 사람이 지나가 지워진 '바닥만 있는' 배경 (회색조).
    격자를 바닥이 보이는 곳에만 칠하려고 쓴다(사람이 격자를 가려 바닥에 칠한 것처럼 보이게)."""
    total = len(cap.files) if isinstance(cap, FrameDir) else int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total < 10:
        return None
    gs = []
    for idx in np.linspace(0, total - 1, min(n, total)).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx)); ok, fr = cap.read()
        if ok:
            gs.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    return np.median(np.stack(gs), axis=0).astype(np.uint8) if gs else None


def ground_mask(frame, bg, heads=None, foot=4.8, thr=30):
    """지금 화면에서 '바닥이 보이는 곳' = 1, 사람이 가린 곳 = 0, 경계는 부드럽게.
    ① 배경(사람 없는 바닥)과 밝기 차이가 작은 곳만 바닥 ② 검은 외투는 검은 아스팔트와 밝기가 비슷해 ①로 안 걸러지므로
    탐지한 머리마다 그 아래 몸(머리 폭 × 2.4, 머리 아래로 머리 높이 × foot)도 사람으로 뺀다."""
    g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    m = (cv2.absdiff(g, cv2.GaussianBlur(bg, (5, 5), 0)) < thr).astype(np.uint8)
    if heads is not None:
        for x1, y1, x2, y2 in heads:
            cx, w, h = (x1 + x2) / 2, x2 - x1, y2 - y1
            cv2.rectangle(m, (int(cx - 1.2 * w), int(y1)), (int(cx + 1.2 * w), int(y2 + foot * h)), 0, -1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))   # 사람 위 작은 점 지우기
    return cv2.GaussianBlur(m.astype(np.float32), (7, 7), 0)[..., None]


def draw(frame, b, cells, n_in, floor, cur, alarm, held, t, args, bg=None, extra=None):
    # 작은 영상(예: 960x540)은 오른쪽 글자판이 다 안 들어가므로 화면용으로만 키워서 그린다 (탐지는 원래 크기로 이미 끝남)
    k = max(1.0, 1000 / frame.shape[0])
    quad = floor.quad
    # 발 위치를 바닥 좌표(m)로 → 오른쪽 '위에서 본 바닥' 지도에 점으로 찍음 (원근 변환 결과를 그대로 보여 줌)
    feet_m = floor.to_floor(np.stack([(b[:, 0] + b[:, 2]) / 2, b[:, 3] + args.foot * (b[:, 3] - b[:, 1])], 1)) if len(b) else np.zeros((0, 2))
    extra = extra or {}
    runners = np.array(extra.get("뛰는 박스", []), float).reshape(-1, 4)
    if k > 1:
        frame = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR)
        b = b * k; cells = [(d, n, p * k) for d, n, p in cells]; quad = quad * k; runners = runners * k
        bg = cv2.resize(bg, (frame.shape[1], frame.shape[0])) if bg is not None else None
    # 화면 정리 (2026-11-26, 사용자 의견 '칸 선 때문에 정신없고 붕 뜬 느낌'):
    #  - 안쪽 2m 칸 선 75개는 영상에 안 그림 → 칸 모양은 오른쪽 '위에서 본 바닥' 지도로 보여 줌
    #  - 영상에는 분석 구역 바깥선 + 붐비는 칸(주의 이상)만. 바닥이 보이는 곳은 진하게, 사람 위는 흐리게 칠해
    #    사람이 칸을 가리는 것처럼 보이게(바닥에 칠한 느낌). 완전히 가리면 빽빽한 장면에서 칸이 거의 안 보여 반만 가림.
    mask = ground_mask(frame, bg) if bg is not None else np.ones(frame.shape[:2] + (1,), np.float32)
    img = frame.astype(np.float32)

    def blend(layer, alpha, keep):                             # 사람 위에서도 keep만큼은 남김
        return img + (layer.astype(np.float32) - img) * (alpha * (keep + (1 - keep) * mask))
    over = frame.copy(); hot = []
    for d, n, poly in cells:
        lv = level_of(d)
        if lv[0]:
            cv2.fillPoly(over, [poly.astype(np.int32)], lv[2][::-1]); hot.append((poly, lv[2][::-1]))
    img = blend(over, 0.6, 0.35)
    over = img.astype(np.uint8)
    for poly, c in hot:                                        # 붐비는 칸 테두리
        cv2.polylines(over, [poly.astype(np.int32)], True, c, 2, cv2.LINE_AA)
    cv2.polylines(over, [quad.astype(np.int32)], True, (255, 255, 255), 2, cv2.LINE_AA)   # 분석 구역 바깥선
    img = blend(over, 0.9, 0.45).astype(np.uint8)
    for x1, y1, x2, y2 in b.astype(int):
        cv2.rectangle(img, (x1, y1), (x2, y2), (52, 104, 235), 2, cv2.LINE_AA)     # 머리 모델 색(보고서와 같은 주황)
    for x1, y1, x2, y2 in runners.astype(int):                                    # 평소보다 훨씬 빠른 사람(뛰기)
        cv2.rectangle(img, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (40, 40, 230), 3, cv2.LINE_AA)
    H, W = img.shape[:2]
    canvas = Image.new("RGB", (W + PANEL, H), (17, 30, 50))
    canvas.paste(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), (0, 0))
    dr = ImageDraw.Draw(canvas)
    best = max(cells, key=lambda c: c[0]) if cells else None
    if best and best[0] > 0:                                   # 가장 붐빈 칸에 숫자
        p = best[2]; cx = p[:, 0].mean(); ty = p[:, 1].min() - 38
        txt = f"㎡당 {best[0]:.1f}명"; tw = dr.textlength(txt, font=F(22))
        dr.rounded_rectangle([cx - tw / 2 - 8, ty, cx + tw / 2 + 8, ty + 32], 6, fill=(17, 30, 50))
        dr.text((cx - tw / 2, ty + 2), txt, font=F(22), fill=(255, 255, 255))
    # 위에서 본 바닥 지도 (글자판 오른쪽 위): 2m 칸 색 + 사람 발 위치 점. 위 = 먼 쪽, 아래 = 카메라 쪽
    s = min(10.0, 300 / floor.d, 100 / floor.w)               # 1m = s px
    mw, mh = floor.w * s, floor.d * s
    mx, my = W + PANEL / 2 - mw / 2, H - 100 - mh             # 글자판 아래쪽 가운데 (위쪽 큰 숫자와 안 겹치게)
    cap = "위에서 본 바닥"
    dr.text((mx + mw / 2 - dr.textlength(cap, font=R(14)) / 2, my - 24), cap, font=R(14), fill=(170, 185, 205))
    for (i, j, _, _), (d, n, _) in zip(floor.cells, cells):
        lv = level_of(d)
        cx0, cy0 = mx + i * CELL * s, my + j * CELL * s
        x1, y1 = cx0 + min(CELL, floor.w - i * CELL) * s - 1, cy0 + min(CELL, floor.d - j * CELL) * s - 1
        if x1 > cx0 + 1 and y1 > cy0 + 1:                      # 바닥이 넓으면 칸이 몇 px뿐이라 끝 칸이 뒤집힐 수 있음
            dr.rectangle([cx0 + 1, cy0 + 1, x1, y1], fill=lv[2] if lv[0] else (38, 54, 78))
    for fx, fy in feet_m:
        if 0 <= fx < floor.w and 0 <= fy < floor.d:
            dr.ellipse([mx + fx * s - 1.6, my + fy * s - 1.6, mx + fx * s + 1.6, my + fy * s + 1.6], fill=(255, 255, 255))
    dr.rectangle([mx, my, mx + mw, my + mh], outline=(255, 255, 255), width=1)
    cap = "▼ 카메라 쪽"
    dr.text((mx + mw / 2 - dr.textlength(cap, font=R(13)) / 2, my + mh + 4), cap, font=R(13), fill=(150, 165, 185))

    # 글자판 간단히 (2026-11-29, 사용자 의견 '오른쪽 글이 너무 많아 번잡'): 큰 숫자 몇 개 + 단계 + 경보만.
    # z점수·뛰기 기준·밀도 지도 칸 수·설정 설명은 화면에서 빼고 끝날 때 콘솔·CSV로만 남김
    x0, y = W + 28, 30
    GRAY, WHITE = (150, 165, 185), (255, 255, 255)
    dr.text((x0, y), "CrowdFace", font=F(28), fill=WHITE)
    if t is not None:
        dr.text((x0 + 180, y + 8), f"{t:.1f}초", font=R(18), fill=GRAY)
    y += 70
    g = extra.get("정답")
    if g is not None:                                           # 정답이 있는 영상(HT21): 실제 · 탐지 · 정확도 나란히
        stats = [("실제", f"{g['실제']}명"), ("탐지", f"{g['탐지']}명"), ("정확도", f"{g['정확도']:.0%}")]
    else:
        stats = [("탐지 인원", f"{len(b)}명"), ("구역 안", f"{n_in}명")]
    cw = (PANEL - 56) / len(stats)
    for i, (k, v) in enumerate(stats):
        dr.text((x0 + i * cw, y), k, font=R(18), fill=GRAY)
        dr.text((x0 + i * cw, y + 24), v, font=F(34), fill=WHITE)
    y += 90
    dr.text((x0, y), "가장 붐빈 칸", font=R(18), fill=GRAY)
    dr.text((x0, y + 24), f"㎡당 {best[0]:.1f}명" if best else "-", font=F(34), fill=WHITE); y += 96
    dr.rounded_rectangle([x0, y, x0 + 150, y + 56], 12, fill=cur[2])             # 현재 단계
    dr.text((x0 + 75 - dr.textlength(cur[1], font=F(32)) / 2, y + 6), cur[1], font=F(32), fill=WHITE)
    if t is not None and cur[0]:
        dr.text((x0 + 166, y + 16), f"{held:.1f}초째", font=R(20), fill=(225, 230, 240))
    y += 72
    if t is not None:                                           # 영상일 때만 시간 조건 경보
        if alarm:
            dr.rounded_rectangle([x0, y, x0 + PANEL - 56, y + 52], 10, fill=alarm[2])
            dr.text((x0 + 14, y + 10), f"경보: {alarm[1]}", font=F(26), fill=WHITE); y += 64
        else:
            dr.text((x0, y), "경보 없음", font=R(20), fill=GRAY); y += 36
        if extra.get("경보"):                                    # 보조 경보: 평소 대비 이상행동은 울릴 때만 표시
            dr.rounded_rectangle([x0, y, x0 + PANEL - 56, y + 44], 10, fill=(200, 40, 200))
            dr.text((x0 + 12, y + 8), f"이상행동: {extra['경보']}", font=F(22), fill=WHITE); y += 54
    lx = x0                                                     # 단계 색 범례 한 줄
    for th, name, c in LEVELS[::-1]:
        dr.rectangle([lx, H - 62, lx + 16, H - 46], fill=c)
        txt = f"{name} {th:g}"; dr.text((lx + 22, H - 66), txt, font=R(16), fill=(225, 230, 240))
        lx += 22 + dr.textlength(txt, font=R(16)) + 18
    dr.text((x0, H - 36), f"㎡당 인원 · {LEVEL_NOTE[0] if LEVEL_NOTE else ''}", font=R(14), fill=GRAY)
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


class FrameDir:
    """프레임 사진 폴더(예: HT21 원본 img1/000001.jpg …)를 영상처럼 읽는다. 초당 프레임은 옆의 seqinfo.ini(frameRate), 없으면 25."""
    def __init__(self, d):
        self.files = sorted(p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".png")); self.i = 0
        ini = d.parent / "seqinfo.ini"
        rate = [l.split("=")[1] for l in ini.read_text().splitlines() if l.startswith("frameRate")] if ini.exists() else []
        self.fps = float(rate[0]) if rate else 25.0

    def read(self):
        if self.i >= len(self.files):
            return False, None
        self.i += 1
        return True, imread(str(self.files[self.i - 1]))

    def get(self, prop):
        return self.fps if prop == cv2.CAP_PROP_FPS else 0

    def set(self, prop, v):
        self.i = int(v)


def foot_factor(a, src, cap, first, model, cfg, cfg_path):
    """발 배수 정하기: 숫자로 주면 그 값, auto면 저장된 값(같은 머리 모델) 또는 전신 YOLO로 새로 잼"""
    if a.foot != "auto":
        return float(a.foot)
    key = f"{a.model}@{a.imgsz}/{a.conf:g}"                     # 배수는 머리 박스 모양(모델·입력·기준)에 따라 다름
    saved = cfg.get("foot", {})
    if key in saved:
        print(f"발 배수 불러옴: × {saved[key]:.2f} ({key})"); return saved[key]
    from foot_calib import calibrate_foot
    frames = [first]
    if cap is not None:                                        # 영상이면 고르게 40장
        n = len(cap.files) if isinstance(cap, FrameDir) else int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        for idx in np.linspace(0, max(n - 1, 0), 40).astype(int)[1:]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx)); ok, fr = cap.read()
            if ok: frames.append(fr)
    head_fn = lambda im: model.predict(im, imgsz=a.imgsz, conf=a.conf, max_det=1000, device=a.device, verbose=False)[0].boxes.xyxy.cpu().numpy()
    k, n_pairs = calibrate_foot(frames, head_fn)
    print(f"발 배수 자동 보정: × {k:.2f} (전신 박스와 짝지은 사람 {n_pairs}명{', 모자라서 기본값' if n_pairs < 30 else ''})")
    if n_pairs >= 30:
        cfg.setdefault("foot", {})[key] = round(k, 3)
        cfg_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    return k


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--floor"); ap.add_argument("--size")
    ap.add_argument("--model", default="head_general_m"); ap.add_argument("--imgsz", type=int, default=960)
    # 신뢰도 기준 0.15: CrowdHuman 검증 4,370장에서 '센 인원 합 = 실제 인원 합'(100.4%)이 되는 값 (0.25면 87%로 덜 셈)
    ap.add_argument("--conf", type=float, default=COUNT_CONF); ap.add_argument("--foot", default="auto")
    ap.add_argument("--max-sec", type=float); ap.add_argument("--device", default=None)
    ap.add_argument("--levels", default="3,5", help="기준(㎡당 명). 2개 = 행정안전부 주의·위험(기본 3,5), 3개 = 서울시 주의·경계·심각(3,4,5). 시연 예: 1,1.67")
    ap.add_argument("--flat-grid", action="store_true", help="격자를 사람 위에 그대로 덧그림 (예전 방식). 기본은 바닥이 보이는 곳에만 칠함")
    ap.add_argument("--no-track", action="store_true", help="간단 추적 끄기 (프레임마다 따로 탐지, 예전 방식 — 박스가 깜박임)")
    ap.add_argument("--switch", type=float, default=2.0, help="칸 탐지 밀도가 ㎡당 이 값 이상이면 밀도 지도(DM-Count)도 봄 (0 = 끔)")
    ap.add_argument("--no-anomaly", action="store_true", help="평소 대비 이상행동 감시 끄기")
    ap.add_argument("--base", type=float, default=10.0, help="이상행동 '평소' 학습 구간(초). 영상이 짧으면 줄임")
    a = ap.parse_args()
    set_levels(list(map(float, a.levels.split(","))))
    src, out = _pl.Path(a.src), _pl.Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    is_video = src.is_dir() or src.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv")
    cap = (FrameDir(src) if src.is_dir() else cv2.VideoCapture(str(src))) if is_video else None
    first = cap.read()[1] if is_video else imread(str(src))
    if first is None:
        sys.exit(f"입력을 읽지 못했습니다: {src}")

    cfg_path = src.with_name(src.name + ".floor.json")
    if a.floor and a.size:
        cfg = {"floor": np.float32(a.floor.split(",")).reshape(4, 2).tolist(), "size": list(map(float, a.size.split(",")))}
    elif cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")); print("바닥 설정 불러옴:", cfg_path)
    else:
        cfg = ask_floor(first, cfg_path)
    floor = Floor(cfg["floor"], cfg["size"])
    model = YOLO(str(ROOT / "models" / f"{a.model}.pt"))
    a.foot = foot_factor(a, src, cap if is_video else None, first, model, cfg, cfg_path)

    import alarm_addons; alarm_addons.BASE = a.base
    from alarm_addons import DMSwitch, AnomalyWatch
    dmsw = DMSwitch(floor, a.foot, a.switch, a.device) if a.switch != 0 else None   # 음수 = 모든 칸에서 밀도 지도도 봄 (머리가 점처럼 작은 초고도 카메라)
    if not is_video:
        b, cells, n_in = process(first, model, floor, a)
        if dmsw:
            dmsw.update(first, b, 0, 1); dd = dmsw.apply([c[0] for c in cells]); cells = [(d, n, p) for d, (_, n, p) in zip(dd, cells)]
        maxd = max((c[0] for c in cells), default=0)
        imwrite(str(out), draw(first, b, cells, n_in, floor, level_of(maxd), None, 0, None, a))
        print(f"머리 {len(b)}명, 구역 안 {n_in}명, 최대 ㎡당 {maxd:.2f}명 → {level_of(maxd)[1]}  저장: {out}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    bg = None if a.flat_grid else build_background(cap)          # 격자 가림 처리용 바닥 배경 (영상 60장 중앙값)
    vw = None; alarm = Alarm(out.with_suffix(".csv")); i = 0; smooth = Smoother(SMOOTH * fps)
    from box_track import BoxTracker
    tracker = None if a.no_track else BoxTracker()
    watch = None if a.no_anomaly else AnomalyWatch(floor, a.foot, fps, a.conf); anom = []
    # 정답(HT21 gt/gt.txt: 프레임, id, x, y, w, h, 사용 여부, …)이 있으면 프레임마다 탐지를 정답과 비교해 화면에 표시
    #  - 탐지율 = 실제 머리 중 박스 위치까지 맞게 찾은 비율(IoU 0.3 이상 1:1 짝) — 헛박스로는 안 오름
    #  - 인원 정확도 = 1 − |탐지 수 − 실제 수| ÷ 실제 수 — 놓친 만큼 헛박스가 있으면 높게 나올 수 있어 탐지율과 같이 봄
    gt = None; gstat = [0, 0, 0, 0.0]                                  # 맞힘 합, 실제 합, 프레임 수, 정확도 합
    gtf = src / ".." / "gt" / "gt.txt" if src.is_dir() else None
    if gtf is not None and gtf.exists():
        g = np.loadtxt(gtf, delimiter=","); g = g[g[:, 6] == 1]
        gt = {int(f): np.c_[g[g[:, 0] == f, 2:4], g[g[:, 0] == f, 2:4] + g[g[:, 0] == f, 4:6]] for f in np.unique(g[:, 0])}
        from tune_infer import match
        print("정답 있음:", gtf)
    while True:
        ok, fr = cap.read()
        if not ok or (a.max_sec and i / fps > a.max_sec):
            break
        t = i / fps
        b, cells, n_in = process(fr, model, floor, a, tracker)
        sm = smooth([c[0] for c in cells])                          # 칸별 1초 평균 → 표시·단계·경보 모두 이 값
        extra = {}
        if dmsw:                                                    # 빽빽한 칸은 밀도 지도도 봄
            dmsw.update(fr, a._dets[a._dets[:, 4] >= a.conf, :4], i, fps); sm = dmsw.apply(sm); extra["밀도지도칸"] = dmsw.n_used
        if watch:
            extra.update(watch.update(i, a._dets))
            if bool(extra.get("경보")) != bool(anom and anom[-1][2] is None):     # 이상행동 경보 시작·해제 시각 기록
                anom.append([t, extra["경보"], None]) if extra.get("경보") else anom[-1].__setitem__(2, t)
        if gt is not None:
            gb = gt.get(i + 1, np.zeros((0, 4))); hit = match(b, gb); n_gt = len(gb)
            acc = max(0.0, 1 - abs(len(b) - n_gt) / max(n_gt, 1))
            gstat[0] += hit; gstat[1] += n_gt; gstat[2] += 1; gstat[3] += acc
            extra["정답"] = {"실제": n_gt, "탐지": len(b), "탐지율": hit / max(n_gt, 1), "정확도": acc,
                           "평균 탐지율": gstat[0] / max(gstat[1], 1), "평균 정확도": gstat[3] / gstat[2]}
        cells = [(d, n, poly) for d, (_, n, poly) in zip(sm, cells)]
        maxd = float(sm.max()) if len(sm) else 0.0
        on, cur, held = alarm.update(t, maxd, n_in)
        img = draw(fr, b, cells, n_in, floor, cur, on, held, t, a, bg, extra)
        if vw is None:                                             # 첫 화면 크기로 저장기 생성
            H, W = img.shape[0] // 2 * 2, img.shape[1] // 2 * 2    # mp4 코덱은 가로·세로가 짝수여야 함
            vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        vw.write(img[:H, :W]); i += 1
        if i % int(fps * 5) == 0:
            print(f"  {t:6.1f}초 처리 중 (머리 {len(b)}명, 최대 ㎡당 {maxd:.2f}명)")
    vw.release(); alarm.save()
    if watch:
        print("이상행동 경보:", "; ".join(f"{s0:.1f}초 {k} → {'끝까지' if e is None else f'{e:.1f}초'}" for s0, k, e in anom) or "없음")
    if gt is not None:
        print(f"정답 비교 (영상 전체): 탐지율 {gstat[0] / max(gstat[1], 1):.1%}, 인원 정확도 평균 {gstat[3] / max(gstat[2], 1):.1%}")
    print(f"영상 저장: {out} ({i}프레임)")


if __name__ == "__main__":
    main()
