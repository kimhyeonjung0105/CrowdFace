"""전환 세기를 눈으로 확인하는 영상: 한산하면 머리 YOLO(박스), 붐비면 DM-Count(밀도 지도)로 바뀌는 순간을 보여 줌.

사용법: python src/switch_video.py [프레임 폴더] [출력.mp4] [--model head_base] [--conf 0.10] [--T 240] [--yolo-only]

- 기준값(신뢰도 0.10, 전환 T=240명)은 switch_count.py가 HT21-02에서 고른 값 (HT21-03에서 고르지 않음).
- 전환 판단은 YOLO 인원의 '1초 평균'으로 한다: 기준 근처에서 프레임마다 모드가 깜빡이지 않게.
- 정답(gt.txt)이 있으면 위쪽에 정답 인원도 함께 표시.
"""
import argparse, pathlib, sys
import numpy as np, cv2, torch
from collections import deque
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cvio import imread
import importlib.util
_s = importlib.util.spec_from_file_location("crowd_flow", ROOT / "src/crowd_flow.py"); cf = importlib.util.module_from_spec(_s); _s.loader.exec_module(cf)
FONT = "C:/Windows/Fonts/malgunbd.ttf"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", nargs="?", default=str(ROOT / "data/ht21/HT21/train/HT21-03/img1"))
    ap.add_argument("out", nargs="?", default=str(ROOT / "results/switch_ht21_03.mp4"))
    ap.add_argument("--model", default="head_base"); ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--T", type=float, default=240); ap.add_argument("--fps", type=float, default=25)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--max-frames", type=int, help="앞 N프레임만 (점검용)")
    ap.add_argument("--yolo-only", action="store_true", help="전환 없이 머리 YOLO만 (DM-Count 계산·표시 안 함)")
    a = ap.parse_args()
    files = sorted(pathlib.Path(a.frames).glob("*.jpg"))[:a.max_frames]
    gtf = pathlib.Path(a.frames).parent / "gt/gt.txt"
    gt = None
    if gtf.exists():
        g = np.loadtxt(gtf, delimiter=","); g = g[g[:, 6] == 1]
        gt = {int(f): int((g[:, 0] == f).sum()) for f in np.unique(g[:, 0])}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    head = YOLO(str(ROOT / "models" / f"{a.model}.pt")); dm = None if a.yolo_only else cf.load_dm(dev)
    hist = deque(maxlen=int(a.fps)); vw = None; log = []
    F1, F2 = ImageFont.truetype(FONT, 40), ImageFont.truetype(FONT, 30)
    for i, p in enumerate(files):
        img = imread(str(p)); H, W = img.shape[:2]
        r = head.predict(img, imgsz=960, conf=a.conf, max_det=3000, verbose=False)[0]
        n_y = len(r.boxes); hist.append(n_y)
        if a.yolo_only:
            den, n_d = None, 0.0
        else:
            den = cf.density(dm, img, dev); n_d = float(den.sum())
        use_dm = (not a.yolo_only) and np.mean(hist) >= a.T                    # 1초 평균으로 판단
        v = img.copy()
        if use_dm:
            d = np.clip(den / (np.percentile(den, 99.7) + 1e-9), 0, 1)
            v = cv2.addWeighted(v, 0.55, cv2.applyColorMap((d * 255).astype(np.uint8), cv2.COLORMAP_JET), 0.45, 0)
        else:
            for x1, y1, x2, y2 in r.boxes.xyxy.cpu().numpy().astype(int):
                cv2.rectangle(v, (x1, y1), (x2, y2), (26, 110, 235), 2)
        # 글자판은 사진 '위에 덧그리지 않고' 위쪽에 따로 붙인다 (덮으면 먼 쪽 인파가 가려져 박스가 안 보임)
        pil = Image.new("RGB", (W, H + 130), (17, 30, 50))
        pil.paste(Image.fromarray(cv2.cvtColor(v, cv2.COLOR_BGR2RGB)), (0, 130)); dr = ImageDraw.Draw(pil)
        mode = "DM-Count (붐빔)" if use_dm else "머리 YOLO (한산)"
        col = (240, 120, 70) if use_dm else (110, 180, 255)
        if a.yolo_only:
            dr.text((24, 12), f"{i / a.fps:5.1f}초 · 머리 YOLO만 ({a.model}, 신뢰도 {a.conf:.2f})", font=F1, fill=col)
            line = f"센 인원 {n_y}명   (1초 평균 {np.mean(hist):.0f}명)"
        else:
            dr.text((24, 12), f"{i / a.fps:5.1f}초 · 지금 세는 방법: {mode}", font=F1, fill=col)
            shown = n_d if use_dm else n_y
            line = f"표시 인원 {shown:.0f}명   |   YOLO {n_y}명 (1초 평균 {np.mean(hist):.0f}, 전환 기준 {a.T:.0f})   ·   DM-Count {n_d:.0f}명"
        if gt:
            line += f"   ·   정답 {gt.get(i + 1, 0)}명"
        dr.text((24, 74), line, font=F2, fill=(230, 235, 242))
        frame = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        h2 = int((H + 130) * a.width / W) // 2 * 2
        frame = cv2.resize(frame, (a.width, h2), interpolation=cv2.INTER_AREA)
        if vw is None:
            vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (a.width, h2))
        vw.write(frame)
        log.append((i, use_dm))
        if i % 100 == 0:
            print(f"{i}/{len(files)}", flush=True)
    vw.release()
    sw = [i for k, (i, u) in enumerate(log) if k and u != log[k - 1][1]]
    print("모드가 바뀐 시각(초):", [round(i / a.fps, 1) for i in sw])
    print("저장:", a.out)


if __name__ == "__main__":
    main()
