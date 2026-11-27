"""
기존 기능 X(COCO 80 클래스 YOLO)로 머리 모델(Y)의 헛박스 거르기.

왜: 머리 모델은 nc=1이라 학습 사진에 없던 의자·화분·테이블을 '배경'으로 배운 적이 없어
    둥글고 어두운 물체를 머리로 잡는다 (MOT20-08 카페 거리). COCO 모델은 이 물체들을 클래스로 안다.
규칙: 머리 박스 중심이 '사물 박스' 안에 있고 + 어떤 '사람 박스' 안에도 없으면 → 헛박스로 보고 뺀다.
      (의자에 앉은 사람의 머리는 의자 박스 안이지만 사람 박스 안이기도 해서 살아남음)

평가 (정답 있는 영상만 숫자로):
  - HT21-01~04: 머리 정답 → IoU 0.3 짝짓기로 재현율·정밀도
  - MOT20-02·03·05: 전신 정답 → 머리 중심이 정답 전신 박스 위쪽 1/3 안이면 '맞음'으로 대신 셈
  - 정답 없는 영상(MOT20-04·08, HT21-11~15): 빠진 박스 수만
실행: python src/obj_filter.py cache   (CPU, 영상마다 50프레임 탐지 저장)
      python src/obj_filter.py eval    (규칙 여러 가지 비교 → results/obj_filter/summary.json)
      python src/obj_filter.py show MOT20-08 [프레임번호]   (전후 비교 사진)
"""
import sys, json, pathlib
import numpy as np, cv2

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cvio import imread, imwrite

OUT = ROOT / "results/obj_filter"
N_FRAMES = 50
HEAD = ("n_site_mix", 0.17)       # 시연·최종 후보 모델과 그 기준
COCO_CONF = 0.15                  # 사물·사람은 낮게 잡아 둠 (규칙에서 다시 거름)
COCO_IMGSZ = 1280                 # 멀리 있는 의자도 잡히게
OBJ = {13: "bench", 24: "backpack", 25: "umbrella", 26: "handbag", 28: "suitcase",
       56: "chair", 57: "couch", 58: "potted plant", 60: "dining table"}
SETS = {"가구": [13, 56, 57, 58, 60], "가구+우산": [13, 25, 56, 57, 58, 60],
        "가구+우산+가방": [13, 24, 25, 26, 28, 56, 57, 58, 60]}


def centers(b):
    return np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2]


def inside(pts, boxes):
    """pts [N,2], boxes [M,4] → [N,M] 점이 박스 안인지"""
    if len(pts) == 0 or len(boxes) == 0:
        return np.zeros((len(pts), len(boxes)), bool)
    x, y = pts[:, 0:1], pts[:, 1:2]
    return (x >= boxes[None, :, 0]) & (x <= boxes[None, :, 2]) & (y >= boxes[None, :, 1]) & (y <= boxes[None, :, 3])


def filter_heads(heads, coco, obj_cls, obj_conf=0.25, person_conf=0.15):
    """heads [N,4], coco [M,6] (xyxy, conf, cls) → 남길 머리 마스크 [N]"""
    c = centers(heads)
    obj = coco[np.isin(coco[:, 5], obj_cls) & (coco[:, 4] >= obj_conf), :4]
    per = coco[(coco[:, 5] == 0) & (coco[:, 4] >= person_conf), :4]
    in_obj = inside(c, obj).any(1)
    in_per = inside(c, per).any(1)
    return ~(in_obj & ~in_per)


# ---------------- 탐지 저장 ----------------
def sequences():
    import video_bench as VB
    return [s for s in VB.sequences() if s["src"] in ("HT21", "MOT20")]   # 높은 카메라만 (MOT16 눈높이는 대상 밖)


def cache():
    from ultralytics import YOLO
    hm = YOLO(str(ROOT / f"models/{HEAD[0]}.pt")); cm = YOLO(str(ROOT / "models/yolo11n.pt"))
    OUT.mkdir(parents=True, exist_ok=True)
    for s in sequences():
        f = OUT / f"{s['name']}.npz"
        if f.exists():
            continue
        fr = s["frames"]; idx = np.linspace(0, len(fr) - 1, min(N_FRAMES, len(fr))).astype(int)
        H, C = [], []
        for i in idx:
            img = imread(str(fr[i]))
            r = hm.predict(img, imgsz=960, conf=HEAD[1], max_det=3000, device="cpu", verbose=False)[0]
            H.append(r.boxes.xyxy.numpy())
            r = cm.predict(img, imgsz=COCO_IMGSZ, conf=COCO_CONF, classes=[0] + list(OBJ), max_det=3000, device="cpu", verbose=False)[0]
            C.append(np.c_[r.boxes.xyxy.numpy(), r.boxes.conf.numpy(), r.boxes.cls.numpy()])
        np.savez(f, idx=idx, heads=np.array(H, dtype=object), coco=np.array(C, dtype=object))
        print(s["name"], "저장", len(idx), "프레임", flush=True)


# ---------------- 평가 ----------------
def evaluate():
    import tune_infer as T
    rules = {"없음": None}
    for nm, cl in SETS.items():
        for oc in (0.25, 0.4):
            rules[f"{nm} (사물≥{oc})"] = (cl, oc)
    out = {}
    for s in sequences():
        f = OUT / f"{s['name']}.npz"
        d = np.load(f, allow_pickle=True)
        res = {}
        for rn, rule in rules.items():
            tp = npred = ngt = removed = removed_ok = 0; counts = []; gts = []
            for k, i in enumerate(d["idx"]):
                h, c = d["heads"][k], d["coco"][k]
                keep = np.ones(len(h), bool) if rule is None else filter_heads(h, c, rule[0], rule[1])
                hk = h[keep]; counts.append(len(hk)); removed += int((~keep).sum())
                g = s["gt"].get(int(i) + 1, np.zeros((0, 4))) if s["gt"] else None
                if g is None:
                    continue
                gts.append(len(g)); ngt += len(g); npred += len(hk)
                if s["gt_kind"] == "head":
                    tp += T.match(hk, g)
                    ok_all = T.match(h, g); removed_ok += ok_all - T.match(hk, g)    # 빼서 잃은 진짜 머리
                else:   # 전신 정답: 머리 중심이 정답 박스 위쪽 1/3 안이면 맞음 (1:1은 아님 → 대략값)
                    top = np.c_[g[:, :2], g[:, 2], g[:, 1] + (g[:, 3] - g[:, 1]) / 3]
                    tp += int(inside(centers(hk), top).any(1).sum())
                    rm = h[~keep]; removed_ok += int(inside(centers(rm), top).any(1).sum())
            r = {"removed_per_frame": removed / len(d["idx"]), "count_mean": float(np.mean(counts))}
            if gts:
                c = np.array(counts, float); gt = np.array(gts, float)
                r.update(gt_mean=float(gt.mean()), MAE=float(np.abs(c - gt).mean()), ratio=float(c.sum() / gt.sum()),
                         precision=tp / max(npred, 1), removed_true=removed_ok, removed=removed)
                if s["gt_kind"] == "head":
                    r["recall"] = tp / max(ngt, 1)
            res[rn] = r
        out[s["name"]] = {"gt_kind": s["gt_kind"], "rules": res}
        print(s["name"], {rn: round(v["removed_per_frame"], 1) for rn, v in res.items()}, flush=True)
    (OUT / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def show(name, k=None):
    """빠지는 박스를 빨강, 남는 박스를 초록, 사물 박스를 파랑으로 그린 사진"""
    s = [q for q in sequences() if q["name"] == name][0]
    d = np.load(OUT / f"{name}.npz", allow_pickle=True)
    if k is None:   # 가장 많이 빠지는 프레임
        k = int(np.argmax([(~filter_heads(h, c, SETS["가구+우산"])).sum() for h, c in zip(d["heads"], d["coco"])]))
    img = imread(str(s["frames"][int(d["idx"][k])])); h, c = d["heads"][k], d["coco"][k]
    keep = filter_heads(h, c, SETS["가구+우산"])
    for b in c[np.isin(c[:, 5], SETS["가구+우산"]) & (c[:, 4] >= 0.25)]:
        cv2.rectangle(img, tuple(map(int, b[:2])), tuple(map(int, b[2:4])), (255, 120, 0), 1)
    for b, ok in zip(h, keep):
        cv2.rectangle(img, tuple(map(int, b[:2])), tuple(map(int, b[2:4])), (0, 200, 0) if ok else (0, 0, 255), 2)
    p = OUT / f"{name}_f{int(d['idx'][k]) + 1}.jpg"; imwrite(str(p), img)
    print(p, "남음", int(keep.sum()), "빠짐", int((~keep).sum()))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "eval"
    if cmd == "cache":
        cache()
    elif cmd == "eval":
        evaluate()
    elif cmd == "show":
        show(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
