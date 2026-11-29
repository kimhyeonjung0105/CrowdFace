"""
자기 학습(pseudo-label)용 '가짜 정답' 만들기: 정답 없는 높은 카메라 영상에서 모델이 찾은 머리를 추적으로 걸러 정답으로 씀.

왜: 처음 보는 곳에서 놓치는 머리의 76%는 '신뢰도가 기준 바로 아래'(check_flicker.py).
    같은 머리가 앞뒤 프레임에서는 확실하게 잡히므로, 추적으로 이어 보면 자신 없던 프레임에도 정답을 붙일 수 있다
    → 모델이 어려워하던 모습(검은 뒤통수·가린 머리·다른 조명)을 사람 라벨 없이 배운다.
규칙 (prune):
  1. 모든 프레임에서 낮은 기준(0.05)으로 탐지 → 앞 프레임 박스와 IoU 0.3 이상이면 같은 머리로 이음 (2프레임까지 놓쳐도 유지)
  2. 정답 = (신뢰도 THR 이상) ∪ (LEN_MIN 프레임 이상 이어지고 한 번이라도 HI 이상인 트랙의 모든 박스, 1~2프레임 빈 곳은 보간)
     → 1~2프레임만 번쩍하는 헛박스(헛박스의 78%)는 빠지고, 기준 아래로 잠깐 내려간 머리는 들어감
  규칙 고르기 (2026-11-28, HT21-03 앞 0~15초에서만 — 시험 구간 25~40초는 안 봄, head_general):
     그냥 기준 0.14 재현율 75.1%·정밀도 87.1% / 0.20 69.3%·92.1% / 추적만(HI 0.5·8프레임) 45.7%·94.6%(너무 엄격)
     → THR 0.25 ∪ 추적(HI 0.3·12프레임) 75.9%·87.7%. 같은 정밀도에서 그냥 기준보다 +1%p 정도라 추적 효과는 작음(정직하게 기록).
     자기 학습 효과는 '시험 장면과 비슷한 새 사진을 87% 정확한 라벨로 더 보는 것'에서 나올 것으로 봄
  3. 확실하지 않은 박스(신뢰도 0.1 이상인데 확실한 트랙이 아님) = 클래스 1 'ignore' → ④ 손실에서 빼기로 학습 (머리인지 모르는 곳을 '배경'으로 배우지 않음)
  4. STEP 프레임마다 한 장씩 학습 사진으로
영상: 정답 없는 높은 카메라 영상 HT21-11·12·13·14·15, MOT20-08 (MOT20-04는 HT21-12와 같은 영상이라 뺌)
  - 시험 영상(HT21-03, MOT20-02·03·05)은 절대 안 씀. 주의: HT21-13은 HT21-03과 같은 시부야(다른 각도), HT21-12는 MOT20-05·HT21-02와 같은 밤 광장.
사용법: python src/pseudo_label.py check [모델]          → HT21-03(정답 있음)에서 이 방법의 가짜 정답 품질 확인 (학습에는 안 씀)
        python src/pseudo_label.py make <모델> <이름>    → data/pseudo_<이름>/ + pseudo.yaml (general 데이터와 합침)
"""
import sys, json, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cvio import imread
from box_track import iou_mat

VIDEOS = ["HT21-11", "HT21-12", "HT21-13", "HT21-14", "HT21-15", "MOT20-08"]
LO, IGN, THR, HI, LEN_MIN, HOLD, STEP, IMGSZ = 0.05, 0.10, 0.25, 0.30, 12, 2, 10, 960
CACHE = ROOT / "results/pseudo"
GEN = ROOT / "data/general"


def seqs():
    import video_bench as VB
    return {s["name"]: s for s in VB.sequences()}


def detect(model_name, s, limit=None):
    """프레임마다 [x1,y1,x2,y2,conf] (신뢰도 LO 이상). results/pseudo/<모델>/<영상>.npz에 저장해 다시 씀"""
    mp = pathlib.Path(model_name) if str(model_name).endswith(".pt") else ROOT / "models" / f"{model_name}.pt"   # 이름 또는 가중치 경로
    f = CACHE / mp.stem / f"{s['name']}.npz"
    if f.exists() and limit is None:
        return list(np.load(f, allow_pickle=True)["dets"])
    from ultralytics import YOLO
    m = YOLO(str(mp)); out = []
    for k, p in enumerate(s["frames"][:limit]):
        r = m.predict(imread(str(p)), imgsz=IMGSZ, conf=LO, max_det=3000, classes=[0], verbose=False)[0]
        out.append(np.c_[r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()])
        if k % 500 == 0:
            print(f"  {s['name']} 탐지 {k}/{len(s['frames'])}", flush=True)
    if limit is None:
        f.parent.mkdir(parents=True, exist_ok=True); np.savez(f, dets=np.array(out, dtype=object))
    return out


def tracks(dets):
    """IoU 1:1로 프레임끼리 이음 → 트랙 목록 [{frames:[], boxes:[], confs:[]}]"""
    done, act = [], []           # act: [트랙, 마지막 박스, 놓친 횟수]
    for t, d in enumerate(dets):
        used = set()
        if act and len(d):
            m = iou_mat(d[:, :4], np.array([a[1] for a in act])); bi, ti = np.nonzero(m >= 0.3)
            taken = set()
            for k in np.argsort(-m[bi, ti]):
                b, a = bi[k], ti[k]
                if b in used or a in taken:
                    continue
                used.add(b); taken.add(a)
                tr = act[a][0]; tr["frames"].append(t); tr["boxes"].append(d[b, :4]); tr["confs"].append(d[b, 4])
                act[a][1] = d[b, :4]; act[a][2] = -1
        nxt = []
        for a in act:
            a[2] += 1                      # 이번에 이어진 트랙은 -1 → 0, 못 이어진 트랙은 놓친 횟수 +1
            if a[2] <= HOLD:
                nxt.append(a)
            else:
                done.append(a[0])
        act = nxt
        for b in range(len(d)):
            if b not in used:
                act.append([{"frames": [t], "boxes": [d[b, :4]], "confs": [d[b, 4]]}, d[b, :4], 0])
    return done + [a[0] for a in act]


def pseudo(dets):
    """프레임마다 (정답 박스 [N,4], ignore 박스 [M,4])"""
    n = len(dets); pos = [[] for _ in range(n)]; inpos = [set() for _ in range(n)]
    for tr in tracks(dets):
        fr, bx, cf = tr["frames"], np.array(tr["boxes"]), np.array(tr["confs"])
        if len(fr) < LEN_MIN or cf.max() < HI:
            continue
        for k, t in enumerate(fr):
            pos[t].append(bx[k]); inpos[t].add(tuple(np.round(bx[k], 2)))
            if k + 1 < len(fr) and fr[k + 1] - t > 1:                  # 1~2프레임 빈 곳은 앞뒤 박스로 보간
                for g in range(t + 1, fr[k + 1]):
                    w = (g - t) / (fr[k + 1] - t); pos[g].append((1 - w) * bx[k] + w * bx[k + 1])
    out = []
    for t, d in enumerate(dets):
        p = np.array(pos[t]).reshape(-1, 4)
        hi = d[d[:, 4] >= THR, :4] if len(d) else np.zeros((0, 4))          # 신뢰도 높은 박스는 트랙과 상관없이 정답
        if len(hi):
            new = hi if not len(p) else hi[iou_mat(hi, p).max(1) < 0.5]
            p = np.r_[p, new]
            for b in new:
                inpos[t].add(tuple(np.round(b, 2)))
        ign = [b[:4] for b in d if b[4] >= IGN and tuple(np.round(b[:4], 2)) not in inpos[t]]
        ign = np.array(ign).reshape(-1, 4)
        if len(ign) and len(p):                                          # 보간 박스와 겹치는 건 ignore에서 뺌
            ign = ign[iou_mat(ign, p).max(1) < 0.3]
        out.append((p, ign))
    return out


def check(model_name="head_general", conf=0.14):
    """HT21-03(정답 있음, 학습엔 안 씀)에서 가짜 정답 품질: 그냥 기준(conf) vs 추적 규칙"""
    import tune_infer as T
    s = seqs()["HT21-03"]; dets = detect(model_name, s)
    g = np.loadtxt(s["frames"][0].parent.parent / "gt/gt.txt", delimiter=",")
    g = g[g[:, 6] == 1]
    ps = pseudo(dets); res = {}
    for name, get in (("그냥 기준 %.2f" % conf, lambda t: dets[t][dets[t][:, 4] >= conf, :4]), ("추적 규칙(가짜 정답)", lambda t: ps[t][0])):
        tp = npred = ngt = 0; nign = 0
        for t in range(0, len(dets), STEP):
            gf = g[g[:, 0] == t + 1]; gb = np.c_[gf[:, 2:4], gf[:, 2:4] + gf[:, 4:6]]
            b = get(t); tp += T.match(b, gb); npred += len(b); ngt += len(gb); nign += len(ps[t][1])
        res[name] = {"재현율": round(tp / ngt, 4), "정밀도": round(tp / max(npred, 1), 4), "박스/프레임": round(npred / (len(dets) / STEP), 1)}
    res["ignore 박스/프레임"] = round(nign / (len(dets) / STEP), 1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    (CACHE / f"check_{model_name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def make(model_name, tag, limit=None, videos=VIDEOS):
    """가짜 정답 데이터 data/pseudo_<tag>/ + general train과 합친 yaml"""
    import os, shutil
    out = ROOT / f"data/pseudo_{tag}"; (out / "images/train").mkdir(parents=True, exist_ok=True); (out / "labels/train").mkdir(parents=True, exist_ok=True)
    S = seqs(); st = {}
    for v in videos:
        s = S[v]; dets = detect(model_name, s, limit); ps = pseudo(dets); n = h = ig = 0
        H, W = imread(str(s["frames"][0])).shape[:2]
        for t in range(0, len(dets), STEP):
            src = s["frames"][t]; name = f"ps_{v}_{t + 1:06d}"
            dst = out / "images/train" / f"{name}.jpg"
            if not dst.exists():
                try: os.link(src, dst)
                except OSError: shutil.copyfile(src, dst)
            L = []
            for c, bs in ((0, ps[t][0]), (1, ps[t][1])):
                for x1, y1, x2, y2 in bs:
                    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
                    if x2 - x1 >= 2 and y2 - y1 >= 2:
                        L.append(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
            (out / "labels/train" / f"{name}.txt").write_text("\n".join(L))
            n += 1; h += len(ps[t][0]); ig += len(ps[t][1])
        st[v] = {"장": n, "머리": h, "ignore": ig}
        print(f"  {v}: {n}장, 가짜 정답 머리 {h:,}개 (장당 {h / max(n, 1):.0f}), ignore {ig:,}", flush=True)
    yaml = out / "pseudo.yaml"
    yaml.write_text(f"train:\n  - {(GEN / 'images/train').as_posix()}\n  - {(out / 'images/train').as_posix()}\n"
                    f"val: {(GEN / 'images/val').as_posix()}\nnames:\n  0: head\n  1: ignore\n", encoding="utf-8")
    (out / "stats.json").write_text(json.dumps({"teacher": model_name, "rules": dict(LO=LO, IGN=IGN, THR=THR, HI=HI, LEN_MIN=LEN_MIN, HOLD=HOLD, STEP=STEP),
                                               "videos": st}, ensure_ascii=False, indent=1), encoding="utf-8")
    for c in out.rglob("*.cache"):
        c.unlink()
    return yaml


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "check":
        check(*(a[1:2] or ["head_general"]))
    elif a and a[0] == "make":
        print(make(a[1], a[2]))
    else:
        print(__doc__)
