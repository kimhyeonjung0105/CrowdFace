"""다시 학습하지 않고 '예측 설정'만 바꿔 머리를 더 찾을 수 있나: 입력 크기(imgsz) × NMS 겹침 기준(iou) × 신뢰도(conf).

사용법: python src/tune_infer.py [모델 이름=head_ht21] [프레임 간격=10]

왜 이렇게 했나
- 시연 영상(HT21-03)에서 머리 모델은 77%만 센다. 다시 학습하기 전에, 공짜로 해 볼 수 있는 설정부터 확인한다.
  · iou: NMS가 '같은 사람'으로 보고 지우는 겹침 기준. 빽빽하면 진짜 옆 사람 머리까지 지울 수 있어 0.5보다 높여 본다.
  · imgsz: 줄일 때 뭉개지는 정보를 줄이려고 960보다 키워 본다 (원본 1920).
- 공정한 비교: 설정은 HT21-02 '검증 구간'(뒤 20%, 학습에 안 쓴 부분)에서 고르고, HT21-03에서는 결과만 확인한다.
- 지표 (박스 위치까지 맞힌 것만 인정, IoU 0.3 이상으로 정답과 1:1 짝)
  · 재현율 = 짝지어진 정답 ÷ 정답 수 (몇 명을 찾았나)
  · 정밀도 = 짝지어진 박스 ÷ 박스 수 (찾은 것 중 진짜 비율)
  · 찾은 비율 = 박스 수 ÷ 정답 수 (인원 세기에 쓰는 값, 헛박스도 섞임)
  · 인원 MAE = 프레임마다 |박스 수 − 정답 수|의 평균
  · 기준 맞춤 = 검증 구간에서 '박스 합 = 정답 합'이 되는 conf를 찾아 그 conf로 다시 잰 값 (calib_conf.py와 같은 생각)
"""
import json, pathlib, sys, time
import numpy as np, torch
from ultralytics import YOLO

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cvio import imread

SRC = ROOT / "data/ht21/HT21/train"
OUT = ROOT / "results/tune_infer"


def load_gt(seq):
    g = np.loadtxt(SRC / seq / "gt/gt.txt", delimiter=",")
    g = g[g[:, 6] == 1]                              # 평가 대상(conf 칸 = 1)만
    return {int(f): g[g[:, 0] == f, 2:6] for f in np.unique(g[:, 0])}   # 프레임 → [x, y, w, h]


def iou_mat(a, b):
    """a [N,4] xyxy, b [M,4] xyxy → IoU [N,M]"""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def match(pred, gt, thr=0.3):
    """1:1 짝짓기: IoU가 큰 쌍부터 차례로 짝짓고, 이미 짝지은 박스·정답은 건너뜀 (thr 이상만) → 맞힌 개수"""
    if len(pred) == 0 or len(gt) == 0:
        return 0
    m = iou_mat(pred, gt)
    pi, gi = np.nonzero(m >= thr)
    order = np.argsort(-m[pi, gi])
    used_p, used_g, n = set(), set(), 0
    for k in order:
        p, g = pi[k], gi[k]
        if p not in used_p and g not in used_g:
            used_p.add(p); used_g.add(g); n += 1
    return n


def run(model, seq, frames, imgsz, iou, conf_min=0.05):
    """프레임마다 낮은 conf(0.05)로 한 번 돌려 두고, conf 기준은 나중에 걸러서 여러 값을 한 번에 본다."""
    gt = load_gt(seq); res = []
    for f in frames:
        img = imread(str(SRC / seq / "img1" / f"{f:06d}.jpg"))
        r = model.predict(img, imgsz=imgsz, conf=conf_min, iou=iou, max_det=3000, verbose=False)[0]
        g = gt.get(f, np.zeros((0, 4))); g = np.c_[g[:, :2], g[:, :2] + g[:, 2:]]
        res.append((r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), g))
    return res


def score(res, conf):
    tp = n_pred = n_gt = 0; err = []
    for xy, cf, g in res:
        p = xy[cf >= conf]
        tp += match(p, g); n_pred += len(p); n_gt += len(g); err.append(abs(len(p) - len(g)))
    return {"conf": round(float(conf), 3), "recall": tp / n_gt, "precision": tp / max(n_pred, 1),
            "found": n_pred / n_gt, "MAE": float(np.mean(err))}


def calib(res):
    """박스 합 = 정답 합이 되는 conf (0.01 단위)"""
    n_gt = sum(len(g) for _, _, g in res)
    best = min(np.arange(0.05, 0.9, 0.01), key=lambda c: abs(sum((cf >= c).sum() for _, cf, _ in res) - n_gt))
    return float(best)


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "head_ht21"
    step = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    model = YOLO(str(ROOT / "models" / f"{name}.pt"))
    n02 = len(list((SRC / "HT21-02/img1").glob("*.jpg"))); cut = int(n02 * 0.8)
    val_frames = list(range(cut + 1, n02 + 1, step))                # HT21-02 뒤 20% (학습에 안 씀)
    test_frames = list(range(1, 1001, step))                        # HT21-03 전체 (시험)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    fast = len(sys.argv) > 3 and sys.argv[3] == "fast"           # fast: 앞 실험에서 쓸 만했던 설정만 (960·1280, iou 0.5)
    for imgsz in ((960, 1280) if fast else (960, 1280, 1600)):
        for iou in ((0.5,) if fast else (0.5, 0.6, 0.7)):
            t = time.time()
            rv = run(model, "HT21-02", val_frames, imgsz, iou)
            c = calib(rv)                                             # 기준은 검증에서만 정함
            rt = run(model, "HT21-03", test_frames, imgsz, iou)
            sec = (time.time() - t) / (len(val_frames) + len(test_frames))
            row = {"imgsz": imgsz, "iou": iou, "conf": c,
                   "val": score(rv, c), "test": score(rt, c), "test_conf020": score(rt, 0.2), "sec_per_img": sec}
            rows.append(row)
            v, s = row["val"], row["test"]
            print(f"imgsz {imgsz} iou {iou}: 기준 {c:.2f} | 검증 재현 {v['recall']:.1%} 정밀 {v['precision']:.1%} 찾은 {v['found']:.0%} MAE {v['MAE']:.1f}"
                  f" | 시험 재현 {s['recall']:.1%} 정밀 {s['precision']:.1%} 찾은 {s['found']:.0%} MAE {s['MAE']:.1f} | {sec*1000:.0f}ms", flush=True)
    json.dump({"model": name, "step": step, "rows": rows}, open(OUT / f"{name}.json", "w"), indent=1)
    print("저장:", OUT / f"{name}.json")


if __name__ == "__main__":
    main()
