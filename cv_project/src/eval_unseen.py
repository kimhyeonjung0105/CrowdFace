"""처음 보는 장소에서도 성능이 유지되나: 현장 적응 모델(n_site_all)이 HT21-03 밖에서 어떤지 확인.

사용법: python src/eval_unseen.py [ch|jhu|ht21test|all]
결과: results/eval_unseen/<데이터>.json, 표는 화면에 출력

왜 이렇게 했나
- n_site_all은 HT21-03(시부야) 앞 15초로 현장 적응해 그 영상 25~40초에서 재현율 85%가 나왔다.
  같은 장소라 '다른 장소에서도 이만큼 되나'는 따로 확인해야 한다 → 학습에 한 번도 안 쓴 데이터 3가지로 본다.
    ch       CrowdHuman 검증 사진 (눈높이 사진, 머리 박스 정답). 짝수 번째로 기준 맞추고 홀수 번째로 평가
    jhu      JHU-CROWD++ 사진 중 정답 500명 이하 (거리·경기장 등 여러 장소, 머리 박스 정답). val로 기준, test로 평가
    ht21test HT21 시험 영상 11~15 (정답 없음) → 같은 프레임의 DM-Count 인원과 비교 (HT21-03에서 DM-Count는 정답의 106%)
- 신뢰도 기준 두 가지로 본다.
    '쓰던 기준'  : 각 모델을 만든 곳에서 정한 값 그대로 (실제로 새 장소에 그냥 설치한 상황)
    '다시 맞춤'  : 그 데이터의 기준용 사진에서 '센 합 = 정답 합'으로 다시 맞춘 값 (기준만 장소마다 맞춘 상황)
- 짝짓기·점수는 tune_infer.py와 같은 함수(IoU 0.3 이상 1:1)라 HT21-03 결과와 바로 비교된다.
"""
import json, pathlib, sys
import numpy as np, torch
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import tune_infer as T
from cvio import imread
from ultralytics import YOLO

OUT = ROOT / "results/eval_unseen"
# 모델 → 쓰던 신뢰도 기준 (만든 곳에서 '센 합 = 정답 합'으로 정한 값)
MODELS = {"head_base": 0.15,     # CrowdHuman 검증 (calib_conf.py)
          "head_ht21": 0.22,     # HT21-02 검증 (overnight E0)
          "n_site_all": 0.17,    # HT21-03 16~24초 (overnight E1)
          "s_site": 0.19}        # HT21-03 16~24초 (overnight E7)
IMGSZ = 960


def predict(m, img):
    r = m.predict(img, imgsz=IMGSZ, conf=0.05, iou=0.5, max_det=3000, verbose=False)[0]
    return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()


# ---------- 데이터별 (사진 경로, 정답 박스 xyxy) ----------
def ch_items():
    d = ROOT / "data/head_yolo"
    ims = sorted((d / "images/val").glob("*.jpg"))[::2]           # 4,370장 중 2,185장
    out = []
    for p in ims:
        lab = d / "labels/val" / (p.stem + ".txt")
        a = np.loadtxt(lab, ndmin=2) if lab.exists() and lab.stat().st_size else np.zeros((0, 5))
        out.append((p, a))                                         # 정규화 좌표 → 사진 크기를 알아야 해서 나중에 변환
    return out


def jhu_items(split, maxn=500):
    d = ROOT / "data/jhu/jhu_crowd_v2.0" / split
    out = []
    for line in open(d / "image_labels.txt"):
        name, n = line.split(",")[:2]
        if not (0 < int(n) <= maxn):
            continue
        g = np.loadtxt(d / "gt" / f"{name}.txt", ndmin=2)[:, :4]    # x y w h (x,y = 머리 중심)
        g = np.c_[g[:, 0] - g[:, 2] / 2, g[:, 1] - g[:, 3] / 2, g[:, 0] + g[:, 2] / 2, g[:, 1] + g[:, 3] / 2]
        out.append((d / "images" / f"{name}.jpg", g))
    return out


def run_items(m, items, yolo_norm=False):
    res = []
    for p, g in items:
        img = imread(str(p))
        if img is None:
            continue
        if yolo_norm:                                              # YOLO 라벨(cx cy w h, 0~1) → 픽셀 xyxy
            H, W = img.shape[:2]
            g = np.c_[(g[:, 1] - g[:, 3] / 2) * W, (g[:, 2] - g[:, 4] / 2) * H,
                      (g[:, 1] + g[:, 3] / 2) * W, (g[:, 2] + g[:, 4] / 2) * H] if len(g) else np.zeros((0, 4))
        xy, cf = predict(m, img)
        res.append((xy, cf, g))
    return res


def row(name, rc, re, used=None):
    """rc: 기준 맞추는 쪽 결과, re: 평가 쪽 결과, used: 쓰던 기준(None이면 다시 맞춘 값을 씀)"""
    c = T.calib(rc)
    used = MODELS.get(name) if used is None else used
    return {"used": T.score(re, c if used is None else used), "recal": T.score(re, c)}


def match_flags(pred, gt, thr=0.3):
    """T.match와 같은 짝짓기인데, 정답 머리마다 맞혔는지(True/False)를 돌려줌 → 빽빽함 구간별 재현율용"""
    hit = np.zeros(len(gt), bool)
    if len(pred) == 0 or len(gt) == 0:
        return hit
    m = T.iou_mat(pred, gt); pi, gi = np.nonzero(m >= thr); used = set()
    for k in np.argsort(-m[pi, gi]):
        p, g = pi[k], gi[k]
        if p not in used and not hit[g]:
            used.add(p); hit[g] = True
    return hit


C_BINS = [(0, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, np.inf)]   # eval_dense.py와 같은 뜻 (이웃 3개 평균 거리 ÷ 머리 폭)


def c_recall(res, conf):
    """빽빽함 c 구간별 재현율: 겹친 머리(c<1)에서 무너지는지 보기"""
    hits = {b: [0, 0] for b in C_BINS}
    for xy, cf, g in res:
        if len(g) < 4:
            continue
        ctr = np.c_[(g[:, 0] + g[:, 2]) / 2, (g[:, 1] + g[:, 3]) / 2]
        d = np.sqrt(((ctr[:, None] - ctr[None]) ** 2).sum(-1)); d.sort(1)
        c = d[:, 1:4].mean(1) / np.maximum(g[:, 2] - g[:, 0], 1)
        h = match_flags(xy[cf >= conf], g)
        for lo, hi in C_BINS:
            k = (c >= lo) & (c < hi); hits[(lo, hi)][0] += int(h[k].sum()); hits[(lo, hi)][1] += int(k.sum())
    return {f"c{lo}-{hi}": (a / n if n else None, n) for (lo, hi), (a, n) in hits.items()}


def show(title, rows):
    print(f"\n== {title} ==")
    print(f"{'모델':12s} | 쓰던 기준: 기준 재현율 정밀도 찾은비율 MAE | 다시 맞춤: 기준 재현율 정밀도 MAE")
    for k, r in rows.items():
        u, c = r["used"], r["recal"]
        print(f"{k:12s} | {u['conf']:.2f} {u['recall']:6.1%} {u['precision']:6.1%} {u['found']:6.0%} {u['MAE']:7.1f}"
              f" | {c['conf']:.2f} {c['recall']:6.1%} {c['precision']:6.1%} {c['MAE']:7.1f}", flush=True)


def eval_ch(models=None, limit=None):
    """models: {이름: 쓰던 기준 또는 None}, limit: 점검용으로 사진 수 줄이기"""
    models = models or MODELS
    items = ch_items()[:limit]; a, b = items[::2], items[1::2]
    rows = {}
    for k, used in models.items():
        m = YOLO(str(ROOT / "models" / f"{k}.pt")) if not str(k).endswith(".pt") else YOLO(str(k))
        rows[pathlib.Path(str(k)).stem] = row(k, run_items(m, a, True), run_items(m, b, True), used)
    show(f"CrowdHuman 검증 (기준 {len(a)}장 / 평가 {len(b)}장)", rows)
    return rows


def eval_jhu(models=None, limit=None, maxn=500, cbins=False):
    """maxn: 정답 인원 상한 (탐지가 의미 있는 500명 이하가 기본). cbins=True면 빽빽함 구간별 재현율도"""
    models = models or MODELS
    a, b = jhu_items("val", maxn)[:limit], jhu_items("test", maxn)[:limit]
    rows = {}
    for k, used in models.items():
        m = YOLO(str(ROOT / "models" / f"{k}.pt")) if not str(k).endswith(".pt") else YOLO(str(k))
        rc, re = run_items(m, a), run_items(m, b)
        name = pathlib.Path(str(k)).stem
        rows[name] = row(k, rc, re, used)
        if cbins:
            rows[name]["c_recall"] = c_recall(re, rows[name]["used"]["conf"])
            print(name, "빽빽함별 재현율:", {kk: (f"{v:.1%}" if v is not None else "-", n) for kk, (v, n) in rows[name]["c_recall"].items()}, flush=True)
    show(f"JHU {maxn}명 이하 (기준 val {len(a)}장 / 평가 test {len(b)}장)", rows)
    return rows


def eval_jhu_eqprec(models, limit=None, maxn=3000, targets=(0.60, 0.75)):
    """같은 정밀도로 맞춘 비교: 모델마다 JHU val에서 '정밀도가 target이 되는 가장 낮은 기준'을 찾고, 그 기준으로 test를 평가.
    왜: '센 합 = 정답 합' 기준은 모델마다 정밀도가 달라(E12: head_base 67%, YOLO26n 51%) 재현율이 높아도 헛박스 덕일 수 있다.
        헛박스 비율을 같게 맞춰야 '겹친 머리를 더 잘 찾는다'를 말할 수 있다."""
    a, b = jhu_items("val", maxn)[:limit], jhu_items("test", maxn)[:limit]
    out = {}
    for k in models:
        m = YOLO(str(ROOT / "models" / f"{k}.pt")) if not str(k).endswith(".pt") else YOLO(str(k))
        rc, re = run_items(m, a), run_items(m, b)
        name = pathlib.Path(str(k)).stem; out[name] = {}
        for t in targets:
            c = next((c for c in np.arange(0.05, 0.95, 0.01) if T.score(rc, c)["precision"] >= t), 0.94)
            s = T.score(re, float(c)); s["c_recall"] = c_recall(re, float(c))
            out[name][f"p{round(t * 100)}"] = s
            print(f"{name} 정밀도 {t:.0%} 기준 {c:.2f}: test 재현율 {s['recall']:.1%} 정밀도 {s['precision']:.1%} | 빽빽함별 "
                  + " ".join(f"{kk} {x:.0%}" for kk, (x, n) in s["c_recall"].items() if x is not None), flush=True)
    return out


def eval_ht21test(step=10):
    import importlib.util
    s = importlib.util.spec_from_file_location("crowd_flow", ROOT / "src/crowd_flow.py")
    cf = importlib.util.module_from_spec(s); s.loader.exec_module(cf)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dm = cf.load_dm(dev); ms = {k: YOLO(str(ROOT / "models" / f"{k}.pt")) for k in MODELS}
    out = {}
    for seq in ("HT21-11", "HT21-12", "HT21-13", "HT21-14", "HT21-15"):
        fs = sorted((ROOT / "data/ht21/HT21/test" / seq / "img1").glob("*.jpg"))[::step]
        n_dm, n_y = [], {k: [] for k in MODELS}
        for p in fs:
            img = imread(str(p)); n_dm.append(float(cf.density(dm, img, dev).sum()))
            for k, m in ms.items():
                xy, c = predict(m, img); n_y[k].append(int((c >= MODELS[k]).sum()))
        d = np.array(n_dm)
        out[seq] = {"frames": len(fs), "dm_mean": float(d.mean()),
                    **{k: {"mean": float(np.mean(v)), "ratio_to_dm": float(np.sum(v) / d.sum()),
                           "corr_with_dm": float(np.corrcoef(v, d)[0, 1]) if np.std(v) > 0 else 0.0}
                       for k, v in n_y.items()}}
        print(f"{seq} ({len(fs)}프레임) DM-Count 평균 {d.mean():.0f}명 | " +
              " | ".join(f"{k} {out[seq][k]['mean']:.0f}명 ({out[seq][k]['ratio_to_dm']:.0%}, 상관 {out[seq][k]['corr_with_dm']:.2f})"
                         for k in MODELS), flush=True)
    return out


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("ch", eval_ch), ("jhu", eval_jhu), ("ht21test", eval_ht21test)):
        if what in (name, "all"):
            json.dump(fn(), open(OUT / f"{name}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
