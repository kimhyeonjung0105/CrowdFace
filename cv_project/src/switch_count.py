"""사람이 적으면 머리 YOLO, 많으면 DM-Count로 '전환'해서 세기 — 전환 기준을 정하고 시연 영상에서 확인.

사용법: python src/switch_count.py [머리 모델=head_ht21] [프레임 간격=10]

왜 이렇게 했나
- 실험 결과: 머리 YOLO는 한산할 때 정확하고(JHU 0~50명 MAE 6 vs DM-Count 20, HT21-03 150명 미만 89%),
  붐비면 놓친다(HT21-03 300명 이상 67%). DM-Count는 반대로 한산하면 부풀리고 붐비면 정확하다.
  → 둘 중 잘하는 쪽을 쓰도록 '전환'한다. 남은 질문은 '언제 바꾸나'(기준값).
- 두 가지 방식
  · 화면 전환: 그 프레임에서 YOLO가 센 인원이 T명 이상이면 DM-Count 인원, 아니면 YOLO 인원.
  · 칸 전환  : 화면을 COLS×ROWS 칸으로 나눠, 칸 안 YOLO 머리가 t명 이상인 칸만 DM-Count 값으로 바꿔 더한다.
                (한 화면 안에서도 한쪽은 붐비고 한쪽은 한산할 수 있어서)
- 공정한 비교: 기준(T, t)은 HT21-02 '검증 구간'(뒤 20%, 학습에 안 씀)에서 고르고, HT21-03(시험)에는 그대로 적용만 한다.
  YOLO 신뢰도 기준도 검증 구간에서 '센 합 = 정답 합'으로 맞춘다.
"""
import json, pathlib, sys
import numpy as np, torch
from ultralytics import YOLO

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cvio import imread
import importlib.util
_s = importlib.util.spec_from_file_location("crowd_flow", ROOT / "src/crowd_flow.py"); cf = importlib.util.module_from_spec(_s); _s.loader.exec_module(cf)

SRC = ROOT / "data/ht21/HT21/train"
OUT = ROOT / "results/switch_count"
COLS, ROWS = 6, 4                      # 1920×1080 → 칸 320×270px


def load_gt(seq):
    g = np.loadtxt(SRC / seq / "gt/gt.txt", delimiter=",")
    g = g[g[:, 6] == 1]
    return {int(f): g[g[:, 0] == f, 2:6] for f in np.unique(g[:, 0])}


def cell_of(cx, cy, W, H):
    return np.clip((cy * ROWS / H).astype(int), 0, ROWS - 1), np.clip((cx * COLS / W).astype(int), 0, COLS - 1)


def collect(head, dm, seq, frames, dev):
    """프레임마다: 정답 칸별 인원, YOLO 머리(conf 0.05 이상, 나중에 기준 적용), DM-Count 칸별 인원"""
    gt = load_gt(seq); out = []
    for f in frames:
        img = imread(str(SRC / seq / "img1" / f"{f:06d}.jpg")); H, W = img.shape[:2]
        r = head.predict(img, imgsz=960, conf=0.05, max_det=3000, verbose=False)[0]
        xy = r.boxes.xyxy.cpu().numpy(); cf_ = r.boxes.conf.cpu().numpy()
        den = cf.density(dm, img, dev)
        dmc = den.reshape(ROWS, H // ROWS, COLS, W // COLS).sum((1, 3))      # 칸별 DM-Count 인원
        g = gt.get(f, np.zeros((0, 4)))
        gr, gc = cell_of(g[:, 0] + g[:, 2] / 2, g[:, 1] + g[:, 3] / 2, W, H)
        gtc = np.zeros((ROWS, COLS)); np.add.at(gtc, (gr, gc), 1)
        hr, hc = cell_of((xy[:, 0] + xy[:, 2]) / 2, (xy[:, 1] + xy[:, 3]) / 2, W, H)
        out.append(dict(gt=gtc, dm=dmc, hr=hr, hc=hc, conf=cf_))
    return out


def head_cells(d, conf):
    m = d["conf"] >= conf
    c = np.zeros((ROWS, COLS)); np.add.at(c, (d["hr"][m], d["hc"][m]), 1)
    return c


def evaluate(data, conf, T=None, t=None):
    """방식별 프레임 인원 → MAE, 찾은 비율, DM-Count를 쓴 비율"""
    err, tot, gts, used = [], 0, 0, 0
    for d in data:
        hc = head_cells(d, conf); g = d["gt"].sum()
        if T is not None:                       # 화면 전환
            use_dm = hc.sum() >= T
            n = d["dm"].sum() if use_dm else hc.sum(); used += use_dm
        elif t is not None:                     # 칸 전환
            sel = hc >= t
            n = np.where(sel, d["dm"], hc).sum(); used += sel.mean()
        else:
            n = hc.sum()
        err.append(abs(n - g)); tot += n; gts += g
    return {"MAE": float(np.mean(err)), "found": float(tot / gts), "dm_share": float(used / len(data))}


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "head_ht21"
    step = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    head = YOLO(str(ROOT / "models" / f"{name}.pt")); dm = cf.load_dm(dev)
    n02 = len(list((SRC / "HT21-02/img1").glob("*.jpg"))); cut = int(n02 * 0.8)
    val = collect(head, dm, "HT21-02", list(range(cut + 1, n02 + 1, step)), dev)
    test = collect(head, dm, "HT21-03", list(range(1, 1001, step)), dev)

    # YOLO 신뢰도 기준: 검증에서 센 합 = 정답 합
    n_gt = sum(d["gt"].sum() for d in val)
    conf = float(min(np.arange(0.05, 0.9, 0.01), key=lambda c: abs(sum(head_cells(d, c).sum() for d in val) - n_gt)))
    # 기준값 고르기 (검증에서 MAE가 가장 낮은 값)
    Ts = list(range(50, 401, 10)); ts = list(range(1, 31))
    T = min(Ts, key=lambda x: evaluate(val, conf, T=x)["MAE"])
    t = min(ts, key=lambda x: evaluate(val, conf, t=x)["MAE"])
    dm_only = lambda data: {"MAE": float(np.mean([abs(d["dm"].sum() - d["gt"].sum()) for d in data])),
                            "found": float(sum(d["dm"].sum() for d in data) / sum(d["gt"].sum() for d in data)), "dm_share": 1.0}
    res = {"model": name, "conf": conf, "T_frame": T, "t_cell": t, "grid": [COLS, ROWS]}
    for split, data in (("val_HT21-02", val), ("test_HT21-03", test)):
        res[split] = {"yolo_only": evaluate(data, conf), "dm_only": dm_only(data),
                      "switch_frame": evaluate(data, conf, T=T), "switch_cell": evaluate(data, conf, t=t)}
    # 참고: 시험에서 기준을 바꾸면 어떻게 되나 (고르는 데는 안 씀)
    res["test_sweep_cell"] = {x: evaluate(test, conf, t=x)["MAE"] for x in (2, 4, 6, 8, 10, 15, 20)}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / f"{name}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"신뢰도 {conf:.2f}, 화면 전환 기준 T={T}명, 칸 전환 기준 t={t}명/칸")
    for split in ("val_HT21-02", "test_HT21-03"):
        print(split)
        for k, v in res[split].items():
            print(f"  {k:13s} MAE {v['MAE']:6.1f}  찾은 비율 {v['found']:.0%}  DM-Count 사용 {v['dm_share']:.0%}")
    print("시험 칸 기준별 MAE(참고):", res["test_sweep_cell"])


if __name__ == "__main__":
    main()
