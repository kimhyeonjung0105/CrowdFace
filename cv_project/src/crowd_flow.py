"""초밀집 군중의 움직임: DM-Count 밀도 + 광류(Farneback)로 칸마다 정체 · 흐름 엇갈림 찾기.

사용법:
  python src/crowd_flow.py <프레임 폴더> <출력 폴더> [--cell 120] [--gap 5] [--every 25] [--max 1000]

왜 이렇게 했나
- 초밀집에서는 머리를 하나씩 못 찾으므로 추적(한 명씩 따라가기)이 안 된다.
  → 인원은 DM-Count(밀도 지도), 움직임은 광류(픽셀이 어디로 갔나)로 본다.
- 광류는 사람을 찾지 않고 화면 전체의 움직임을 재므로, 빽빽해서 군중이 한 덩어리처럼 움직일수록 오히려 잘 맞는다.
- 칸(기본 120px)마다 세 값을 낸다.
    인원      : 그 칸의 밀도 지도 합
    속도      : 칸 안 움직임 크기의 평균 (픽셀/초)
    방향 일치 : |평균 움직임 벡터| ÷ 평균 움직임 크기 (1 = 모두 같은 방향, 0 = 제각각/서로 반대)
- 위험 징후(붐비는 칸만, 인원 상위 칸 기준):
    정체      : 붐비는데 거의 안 움직임
    엇갈림    : 붐비고 움직이는데 방향이 제각각 (서로 부딪히거나 밀림)
- 바닥 원근 변환을 하지 않으므로 속도는 m/s가 아니라 픽셀/초다. 칸 크기도 화면 기준이라 먼 칸일수록 실제 넓이가 크다.
  (기준값은 이 영상 안에서 비교용. 실제 ㎡ · m/s 기준은 바닥 4점 설정 후에 가능)
"""
import argparse, csv, json, pathlib, sys
import numpy as np, cv2, torch
from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cvio import imread, imwrite   # 한글 경로에서도 되는 imread/imwrite
sys.path.insert(0, str(ROOT / "refs" / "DM-Count"))
import torch.utils.model_zoo as mz; mz.load_url = lambda *a, **k: {}   # ImageNet 초기 가중치는 필요 없음
from models import vgg19

FONT = "C:/Windows/Fonts/malgunbd.ttf"
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_dm(dev):
    m = vgg19()
    m.load_state_dict(torch.load(ROOT / "refs/DM-Count/pretrained_models/model_qnrf.pth", map_location="cpu"))
    return m.eval().to(dev)


@torch.no_grad()
def density(m, img_bgr, dev):
    """DM-Count 밀도 지도. 학습 때와 같은 ImageNet 정규화를 꼭 써야 한다(빼면 인원이 크게 바뀜)."""
    x = (cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - MEAN) / STD
    x = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(dev)
    d, _ = m(x)
    d = d[0, 0].float().cpu().numpy()                        # 1/8 크기 지도, 합 = 인원
    H, W = img_bgr.shape[:2]
    up = cv2.resize(d, (W, H), interpolation=cv2.INTER_LINEAR)   # 원본 크기로 키우고
    return up * (d.sum() / max(up.sum(), 1e-6))                    # 합(인원)은 그대로 유지


def flow(a_bgr, b_bgr, scale=0.5):
    """Farneback 광류: 두 프레임 사이 픽셀 이동 (원본 픽셀 단위로 되돌림)."""
    ga = cv2.cvtColor(cv2.resize(a_bgr, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(cv2.resize(b_bgr, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
    f = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    return cv2.resize(f, (a_bgr.shape[1], a_bgr.shape[0])) / scale


def cells(den, fl, cell, fps_gap):
    """칸마다 [인원, 속도(px/s), 방향 일치, 평균 vx, 평균 vy]."""
    H, W = den.shape
    out = []
    for y in range(0, H - cell + 1, cell):
        row = []
        for x in range(0, W - cell + 1, cell):
            v = fl[y:y + cell, x:x + cell].reshape(-1, 2) * fps_gap   # 픽셀/초
            sp = np.linalg.norm(v, axis=1)
            mv = v.mean(0)
            coh = np.linalg.norm(mv) / (sp.mean() + 1e-6)
            row.append([den[y:y + cell, x:x + cell].sum(), sp.mean(), coh, mv[0], mv[1]])
        out.append(row)
    return np.array(out)  # [행, 열, 5]


def draw(img, den, C, flags, cell, info):
    H, W = img.shape[:2]
    d = np.clip(den / (np.percentile(den, 99.7) + 1e-9), 0, 1)
    heat = cv2.applyColorMap((d * 255).astype(np.uint8), cv2.COLORMAP_JET)
    v = cv2.addWeighted(img, 0.6, heat, 0.4, 0)
    for r in range(C.shape[0]):
        for c in range(C.shape[1]):
            x0, y0 = c * cell, r * cell
            f = flags[r, c]
            if f:
                col = (40, 40, 230) if f == 1 else (0, 200, 255)   # 정체 = 빨강, 엇갈림 = 노랑
                cv2.rectangle(v, (x0 + 2, y0 + 2), (x0 + cell - 2, y0 + cell - 2), col, 5)
            cx, cy = x0 + cell // 2, y0 + cell // 2
            vx, vy = C[r, c, 3], C[r, c, 4]
            k = 0.5                                                  # 화살표 길이 = 0.5초 동안 이동
            cv2.arrowedLine(v, (cx, cy), (int(cx + vx * k), int(cy + vy * k)), (255, 255, 255), 3, cv2.LINE_AA, tipLength=0.3)
    p = Image.fromarray(cv2.cvtColor(v, cv2.COLOR_BGR2RGB)); dr = ImageDraw.Draw(p)
    F = ImageFont.truetype(FONT, 34)
    dr.rectangle([0, 0, W, 60], fill=(17, 30, 50))
    dr.text((20, 10), info, font=F, fill=(255, 255, 255))
    lg = "빨간 칸 = 정체   노란 칸 = 흐름 엇갈림   화살표 = 0.5초 이동"
    dr.text((W - dr.textlength(lg, font=F) - 20, 10), lg, font=F, fill=(255, 225, 120))
    return cv2.cvtColor(np.array(p), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames"); ap.add_argument("out")
    ap.add_argument("--cell", type=int, default=120, help="칸 크기(px)")
    ap.add_argument("--gap", type=int, default=5, help="광류를 잴 프레임 간격 (25fps면 5 = 0.2초)")
    ap.add_argument("--every", type=int, default=25, help="몇 프레임마다 계산할지 (25 = 1초에 한 번)")
    ap.add_argument("--fps", type=float, default=25)
    ap.add_argument("--max", type=int, default=100000)
    a = ap.parse_args()
    files = sorted(pathlib.Path(a.frames).glob("*.jpg"))[:a.max]
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = load_dm(dev)
    fps_gap = a.fps / a.gap
    rows, allC = [], []
    idx = list(range(0, len(files) - a.gap, a.every))
    # 1차: 칸 값 계산
    for i in idx:
        A, B = imread(str(files[i])), imread(str(files[i + a.gap]))
        den = density(m, A, dev)
        C = cells(den, flow(A, B), a.cell, fps_gap)
        allC.append((i, den, C))
        print(f"frame {i}: 인원 {den.sum():.0f}")
    # 기준값: 영상 전체 칸 분포에서 정함 (붐빔 = 인원 상위 25%, 정체 = 속도 하위 20%, 엇갈림 = 방향 일치 하위 20%)
    st = np.concatenate([c.reshape(-1, 5) for _, _, c in allC])
    th_n = np.percentile(st[:, 0], 75); th_sp = np.percentile(st[:, 1], 20); th_coh = np.percentile(st[:, 2], 20)
    thr = {"busy_people_per_cell": float(th_n), "stop_speed_px_s": float(th_sp), "coherence": float(th_coh)}
    print("기준", thr)
    vw = None
    for i, den, C in allC:
        busy = C[..., 0] >= th_n
        flags = np.zeros(C.shape[:2], int)
        flags[busy & (C[..., 1] <= th_sp)] = 1                      # 정체
        flags[busy & (C[..., 1] > th_sp) & (C[..., 2] <= th_coh)] = 2  # 엇갈림
        info = f"{i / a.fps:5.1f}초 · 밀도 지도 인원 {den.sum():.0f}명 · 정체 {int((flags == 1).sum())}칸 · 엇갈림 {int((flags == 2).sum())}칸"
        frame = draw(imread(str(files[i])), den, C, flags, a.cell, info)
        imwrite(str(out / f"flow_{i:04d}.jpg"), frame)
        if vw is None:
            vw = cv2.VideoWriter(str(out / "flow.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 2, (frame.shape[1], frame.shape[0]))
        vw.write(frame)
        b = C[busy]
        rows.append([i, round(i / a.fps, 2), round(float(den.sum()), 1), int((flags == 1).sum()), int((flags == 2).sum()),
                     round(float(b[:, 1].mean()) if len(b) else 0, 1), round(float(b[:, 2].mean()) if len(b) else 0, 3)])
    vw.release()
    with open(out / "flow.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["frame", "sec", "people", "stop_cells", "conflict_cells", "busy_speed_px_s", "busy_coherence"]); w.writerows(rows)
    json.dump({"thresholds": thr, "cell": a.cell, "gap": a.gap, "every": a.every}, open(out / "flow.json", "w"), ensure_ascii=False, indent=1)
    print("저장:", out)


if __name__ == "__main__":
    main()
