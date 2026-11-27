"""
박스 깜박임 원인 확인 (CPU, 약 3분) → results/check_flicker/

깜박임 = 같은 머리가 프레임마다 잡혔다 안 잡혔다 하는 것. 정답 머리마다 추적 ID가 있는 HT21-03의
25~40초(프레임 626~1000, n_site_mix 학습에 안 쓴 구간)를 연속으로 보며 원인을 나눈다.
  - 놓친 프레임에서 그 머리 자리에 박스가 있었나?
      ① 기준 바로 아래: 신뢰도 0.05~기준 사이 박스가 있음 → '기준선 출렁임'
      ② 박스는 기준 넘게 있지만 위치가 어긋남(IoU<0.3) → '박스 흔들림'
      ③ 아무 박스도 없음 → 모델이 그 순간 못 봄
  - 머리 크기·가림 정도(정답 visibility)별 깜박임 비율
  - 헛박스가 몇 프레임 이어지나 (1~2프레임만 나타나는 '번쩍 헛박스' 비율)
그리고 학습 없이 고치는 방법을 시험: 이전 프레임에 있던 박스는 낮은 기준(0.08)으로 이어 주기(이력 기준, hysteresis).
실행: python src/check_flicker.py
"""
import sys, json, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cvio import imread
import tune_infer as T

SEQ = ROOT / "data/ht21/HT21/train/HT21-03"
F0, F1 = 626, 1000
MODEL, CONF, IMGSZ = "n_site_mix", 0.17, 960
OUT = ROOT / "results/check_flicker"


def load_gt():
    g = np.loadtxt(SEQ / "gt/gt.txt", delimiter=",")
    g = g[(g[:, 6] == 1) & (g[:, 0] >= F0) & (g[:, 0] <= F1)]
    return g        # frame, id, x, y, w, h, conf, class, visibility


def detect():
    f = OUT / "dets.npz"
    if f.exists():
        d = np.load(f, allow_pickle=True); return list(d["dets"])
    from ultralytics import YOLO
    m = YOLO(str(ROOT / f"models/{MODEL}.pt")); dets = []
    for fr in range(F0, F1 + 1):
        r = m.predict(imread(str(SEQ / f"img1/{fr:06d}.jpg")), imgsz=IMGSZ, conf=0.05, max_det=3000, device="cpu", verbose=False)[0]
        dets.append(np.c_[r.boxes.xyxy.numpy(), r.boxes.conf.numpy()])
        if fr % 75 == 0:
            print("  프레임", fr, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(f, dets=np.array(dets, dtype=object)); return dets


def match_pairs(pred, gt, thr=0.3):
    """1:1 짝 (pred idx → gt idx) 사전"""
    if len(pred) == 0 or len(gt) == 0:
        return {}
    m = T.iou_mat(pred, gt); pi, gi = np.nonzero(m >= thr); order = np.argsort(-m[pi, gi])
    up, ug, pairs = set(), set(), {}
    for k in order:
        p, q = pi[k], gi[k]
        if p not in up and q not in ug:
            up.add(p); ug.add(q); pairs[p] = q
    return pairs


def hysteresis(dets, hi=CONF, lo=0.08, iou=0.3):
    """이력 기준: 새 박스는 hi 이상만, 이전 프레임에 남은 박스와 IoU≥iou로 이어지면 lo 이상도 남김"""
    out, prev = [], np.zeros((0, 4))
    for d in dets:
        keep = d[:, 4] >= hi
        if len(prev) and len(d):
            cont = (T.iou_mat(d[:, :4], prev) >= iou).any(1) & (d[:, 4] >= lo)
            keep |= cont
        k = d[keep]; out.append(k); prev = k[:, :4]
    return out


def analyse(boxes_per_frame, dets_all, g):
    """boxes_per_frame: 프레임마다 최종 박스 [N,4+]. dets_all: 신뢰도 0.05 이상 전부 (원인 분류용)"""
    ids = np.unique(g[:, 1]).astype(int)
    hit = {i: {} for i in ids}; info = {}
    tp = npred = ngt = 0; fp_boxes = []
    for k, fr in enumerate(range(F0, F1 + 1)):
        gf = g[g[:, 0] == fr]; gb = np.c_[gf[:, 2:4], gf[:, 2:4] + gf[:, 4:6]]
        b = boxes_per_frame[k][:, :4]; pairs = match_pairs(b, gb)
        tp += len(pairs); npred += len(b); ngt += len(gb)
        matched_g = set(pairs.values())
        for j, row in enumerate(gf):
            i = int(row[1]); hit[i][fr] = j in matched_g
            info[(i, fr)] = (row[5], row[8], gb[j])
        fp_boxes.append(b[[p for p in range(len(b)) if p not in pairs]])
    # 깜박임 = 잡힘 → (1~2프레임 놓침) → 다시 잡힘
    flick, causes, by_size, by_vis = 0, {"① 기준 바로 아래": 0, "② 박스 위치 어긋남": 0, "③ 박스 없음": 0}, {}, {}
    gap_frames = []
    for i, h in hit.items():
        frs = sorted(h); seq = [h[f] for f in frs]
        for a in range(len(seq)):
            if seq[a] or a == 0 or not seq[a - 1]:
                continue
            e = a
            while e < len(seq) and not seq[e]:
                e += 1
            if e < len(seq) and e - a <= 2 and frs[e] - frs[a - 1] == e - a + 1:
                flick += 1
                for q in range(a, e):
                    gap_frames.append((i, frs[q]))
    for i, fr in gap_frames:
        hgt, vis, gb = info[(i, fr)]
        d = dets_all[fr - F0]
        iou = T.iou_mat(d[:, :4], gb[None])[:, 0] if len(d) else np.zeros(0)
        if len(d) and ((iou >= 0.3) & (d[:, 4] < CONF)).any():
            causes["① 기준 바로 아래"] += 1
        elif len(d) and ((iou > 0.05) & (d[:, 4] >= CONF)).any():
            causes["② 박스 위치 어긋남"] += 1
        else:
            causes["③ 박스 없음"] += 1
    # 머리 크기·가림별 깜박임 비율 = 깜박임 프레임 수 ÷ 그 구간 정답 수
    gap = set(gap_frames)
    for (i, fr), (hgt, vis, gb) in info.items():
        s = "<30px" if hgt < 30 else ("30~40px" if hgt < 40 else "40px+")
        v = "많이 가림(<0.5)" if vis < 0.5 else ("조금 가림(0.5~0.9)" if vis < 0.9 else "안 가림")
        for dct, key in ((by_size, s), (by_vis, v)):
            a = dct.setdefault(key, [0, 0]); a[0] += (i, fr) in gap; a[1] += 1
    # 헛박스 지속 길이: 이전 프레임 헛박스와 IoU≥0.3이면 이어짐
    runs, cur = [], []
    prev, prev_len = np.zeros((0, 4)), np.zeros(0, int)
    for fb in fp_boxes:
        ln = np.ones(len(fb), int)
        if len(prev) and len(fb):
            m = T.iou_mat(fb, prev); j = m.argmax(1); ok = m.max(1) >= 0.3
            ln[ok] = prev_len[j[ok]] + 1
            ended = np.setdiff1d(np.arange(len(prev)), j[ok]); runs += prev_len[ended].tolist()
        else:
            runs += prev_len.tolist()
        prev, prev_len = fb, ln
    runs += prev_len.tolist(); runs = np.array(runs)
    n_f = F1 - F0 + 1
    return {"재현율": tp / ngt, "정밀도": tp / max(npred, 1), "박스/프레임": npred / n_f,
            "깜박임 횟수/프레임": flick / n_f, "깜박임 원인(놓친 프레임 수)": causes,
            "머리 크기별 깜박임 비율": {k: round(a / b, 4) for k, (a, b) in by_size.items()},
            "가림별 깜박임 비율": {k: round(a / b, 4) for k, (a, b) in by_vis.items()},
            "헛박스 수": int(len(runs)), "1~2프레임만 나온 헛박스 비율": float((runs <= 2).mean()) if len(runs) else 0,
            "10프레임 넘게 이어진 헛박스 비율": float((runs > 10).mean()) if len(runs) else 0}


def main():
    g = load_gt(); dets = detect()
    res = {"기본 (기준 0.17)": analyse([d[d[:, 4] >= CONF] for d in dets], dets, g)}
    for lo in (0.10, 0.08, 0.05):
        res[f"이력 기준 (새 0.17 · 이어짐 {lo})"] = analyse(hysteresis(dets, lo=lo), dets, g)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
