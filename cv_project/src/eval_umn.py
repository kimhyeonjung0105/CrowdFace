"""
이상행동(패닉으로 흩어져 뛰기) 감지를 정답 있는 공개 영상으로 확인: UMN 'Unusual Crowd Activity' (CPU) → results/umn/

데이터: https://mha.cs.umn.edu/proj_events.shtml (Crowd-Activity-All.avi, 320×240, 30fps, 7,739프레임, 장소 3곳·장면 11개)
  - 장면마다 평범하게 걷다가 끝에 사람들이 한꺼번에 흩어져 뜀. 이상 구간에는 화면 왼쪽 위에 빨간 'Abnormal Crowd Activity' 글자가 있음
    → 그 빨간 글자를 프레임마다 읽어 정답(0 평소 / 1 이상)으로 씀
  - 바닥 원근 변환 정보가 없어 속도는 m/s 대신 '머리 폭/초'로 잼 (머리 폭 ≈ 0.2m 가정: 걷기 1.2m/s ≈ 6, 뛰기 2.5m/s ≈ 12)
방법: head_general 머리 탐지(2프레임마다, 15fps) → IDTracker(head_track.py) → 사람마다 지난 1초 속도 → 프레임 점수
  - 점수 = 뛰는 사람(속도 ≥ RUN 머리폭/초) 비율, 평균 속도
  - 프레임 단위 AUC (UMN 논문들의 표준 평가) + 경보(점수가 기준을 0.5초 넘게 넘음)의 감지 지연·헛경보
사용법: python src/eval_umn.py [detect|eval]   (detect는 CPU로 오래 걸림, 결과는 results/umn/dets.npz에 저장)
"""
import sys, json, pathlib, time
import numpy as np, cv2

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import head_track as H

VID = ROOT / "data/umn/Crowd-Activity-All.avi"
OUT = ROOT / "results/umn"
STEP, FPS0 = 2, 30
DEV = 0 if __import__("torch").cuda.is_available() else "cpu"   # GPU 있으면 GPU (CPU면 약 40분, GPU면 몇 분)
FPS = FPS0 / STEP
RUN, WIN = 10.0, int(FPS)          # 뛰기 기준(머리 폭/초), 속도 창 1초
SCENES = [(0, 1453, "잔디밭"), (1453, 5596, "실내 복도"), (5596, 7739, "광장")]


def frames():
    c = cv2.VideoCapture(str(VID)); i = 0
    while True:
        ok, f = c.read()
        if not ok:
            return
        yield i, f; i += 1


def labels():
    """왼쪽 위 빨간 글자 → 이상(1). 빨강 = R 큼, G·B 작음"""
    lab = []
    for _, f in frames():
        roi = f[0:30, 0:180].astype(int); red = (roi[..., 2] > 150) & (roi[..., 1] < 90) & (roi[..., 0] < 90)
        lab.append(int(red.sum() > 200))                        # 글자는 빨강 약 450화소, 빨간 옷은 50 안팎
    lab = np.array(lab)                                          # 빨간 옷 등으로 몇 프레임 튀는 것은 0.5초 중앙값으로 거름
    pad = np.r_[np.zeros(7, int), lab, np.zeros(7, int)]
    return np.array([int(np.median(pad[i:i + 15])) for i in range(len(lab))])


def detect(model="head_general"):
    f = OUT / "dets.npz"
    if f.exists():
        return list(np.load(f, allow_pickle=True)["dets"])
    from ultralytics import YOLO
    m = YOLO(str(ROOT / "models" / f"{model}.pt")); out = []; t0 = time.time()
    for i, fr in frames():
        if i % STEP:
            continue
        fr = fr.copy(); fr[0:30, 0:180] = 0                     # 정답 글자가 탐지에 섞이지 않게 가림
        r = m.predict(fr, imgsz=960, conf=0.05, max_det=1000, classes=[0], device=DEV, verbose=False)[0]
        out.append(np.c_[r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()])
        if i % 600 == 0:
            print(f"  {i}/7739 ({time.time() - t0:.0f}초)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True); np.savez(f, dets=np.array(out, dtype=object))
    return out


def auc(score, y):
    o = np.argsort(score); r = np.empty(len(score)); r[o] = np.arange(1, len(score) + 1)
    n1, n0 = y.sum(), (1 - y).sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def evaluate():
    lab = labels()[::STEP]; dets = detect(); n = min(len(lab), len(dets)); lab = lab[:n]
    t = H.IDTracker(); hist = {}; run_frac, mean_sp, npeople = [], [], []
    for f in range(n):
        tr = t.update(dets[f]); sp = []
        for i, b in tr:
            c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]); w = max(b[2] - b[0], 3)
            h = hist.setdefault(i, {}); h[f] = (c, w)
            for k in [k for k in h if k < f - WIN]:
                del h[k]
            if len(h) >= 0.6 * WIN and min(h) <= f - WIN + 2:
                fs = sorted(h); X = np.array(fs, float); Y = np.array([h[k][0] for k in fs])
                v = np.linalg.lstsq(np.c_[X, np.ones_like(X)], Y, rcond=None)[0][0] * FPS
                sp.append(np.linalg.norm(v) / np.median([h[k][1] for k in fs]))     # 머리 폭/초
        sp = np.array(sp); npeople.append(len(tr))
        run_frac.append(float((sp >= RUN).mean()) if len(sp) >= 3 else 0.0); mean_sp.append(float(sp.mean()) if len(sp) else 0.0)
    run_frac, mean_sp = np.array(run_frac), np.array(mean_sp)
    res = {"프레임(15fps)": n, "이상 프레임 비율": round(float(lab.mean()), 3),
           "AUC 뛰는 사람 비율": round(auc(run_frac, lab), 4), "AUC 평균 속도": round(auc(mean_sp, lab), 4), "장소별": {}}
    for a, b, nm in SCENES:
        s = slice(a // STEP, min(b // STEP, n)); y = lab[s]
        if 0 < y.sum() < len(y):
            res["장소별"][nm] = {"AUC 뛰는 비율": round(auc(run_frac[s], y), 4), "AUC 평균 속도": round(auc(mean_sp[s], y), 4)}
    # 경보: 뛰는 사람 비율 ≥ thr 가 0.5초 이어지면. thr는 잔디밭(첫 장소)에서 고르고 나머지 두 장소에서 확인
    def alarms(score, thr):
        on = np.zeros(len(score), bool); k = 0
        for i, v in enumerate(score):
            k = k + 1 if v >= thr else 0; on[i] = k >= int(0.5 * FPS)
        return on
    def events(y):
        e, s = [], None
        for i, v in enumerate(list(y) + [0]):
            if v and s is None: s = i
            if not v and s is not None: e.append((s, i)); s = None
        return e
    first = slice(0, 1453 // STEP)
    best = None
    for thr in np.arange(0.05, 0.8, 0.05):
        on = alarms(run_frac[first], thr); y = lab[first]
        fa = float((on & (y == 0)).sum() / FPS); hit = all(on[a:b].any() for a, b in events(y))
        if hit and (best is None or fa < best[1]):
            best = (float(thr), fa)
    thr = best[0] if best else 0.3
    on = alarms(run_frac, thr); ev = events(lab); delays, missed = [], 0
    for a, b in ev:
        k = np.nonzero(on[a:b])[0]
        if len(k): delays.append(k[0] / FPS)
        else: missed += 1
    res["경보"] = {"기준(뛰는 비율, 잔디밭에서 고름)": round(thr, 2), "이상 장면 수": len(ev), "놓친 장면": missed,
                 "감지 지연 초 (장면별)": [round(d, 2) for d in delays], "평소 구간 헛경보 시간(초)": round(float((on & (lab == 0)).sum() / FPS), 1),
                 "평소 구간 길이(초)": round(float((lab == 0).sum() / FPS), 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "series.npz", lab=lab, run_frac=run_frac, mean_sp=mean_sp, npeople=npeople, on=on)
    (OUT / "eval.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


def evaluate_relative():
    """2판 (2026-11-29): 절대 기준(뛰기 10 머리폭/초)은 실패(AUC 0.51) → 원인과 고친 점
      - 실제 재 보니 이 영상의 걷기 1.7, 뛰기 5~8 머리폭/초 (머리 폭 6px, 박스 여백 때문에 '머리 폭 0.2m' 가정이 틀림)
      - 패닉 뒤 1~3초면 모두 화면 밖으로 나가 사람이 없음(탐지 평소 14 → 이상 3.8명) → 점수 0이 됨
     고친 점수: 장소마다 처음 10초(평소)를 기준으로 한 z점수 — max(평균 속도 z, 3초 안 사람 수 감소 z)
      - 사람이 없으면 직전 속도 유지, 0.5초 평균. 경보 = 점수가 기준을 0.5초 넘게 넘음, 기준은 잔디밭에서만 고르고 복도·광장에서 확인
     주의: '사람 수 감소'가 잘 듣는 건 이 연출 영상에서 모두 화면 밖으로 뛰어나가기 때문. 실제 압사(못 빠져나감)에는 안 맞을 수 있음"""
    S = np.load(OUT / "series.npz"); lab = S["lab"]; n = S["npeople"].astype(float); m = S["mean_sp"].copy()
    for i in range(1, len(m)):
        if n[i] < 2:
            m[i] = m[i - 1]
    sm = lambda x, k=8: np.convolve(x, np.ones(k) / k, "same")
    W = int(3 * FPS)
    drop = np.array([1 - n[i] / max(n[max(0, i - W):i + 1].max(), 1) for i in range(len(n))])
    sc = [(a // STEP, min(b // STEP, len(lab)), nm) for a, b, nm in SCENES]
    def z(x):
        o = np.zeros_like(x)
        for a, b, _ in sc:
            base = x[a:a + int(10 * FPS)]; o[a:b] = (x[a:b] - base.mean()) / (base.std() + 1e-6)
        return o
    feats = {"평균 속도": sm(m), "사람 수 감소": sm(drop)}
    feats["max(속도 z, 감소 z)"] = np.maximum(z(sm(m)), z(sm(drop)))
    res = {k: {"전체 AUC": round(auc(v, lab), 3), **{nm: round(auc(v[a:b], lab[a:b]), 3) for a, b, nm in sc}} for k, v in feats.items()}
    score = feats["max(속도 z, 감소 z)"]
    def alarms(x, thr):
        on = np.zeros(len(x), bool); k = 0
        for i, v in enumerate(x):
            k = k + 1 if v >= thr else 0; on[i] = k >= int(0.5 * FPS)
        return on
    def events(y):
        e, s = [], None
        for i, v in enumerate(list(y) + [0]):
            if v and s is None: s = i
            if not v and s is not None: e.append((s, i)); s = None
        return e
    a0, b0, _ = sc[0]; best = None
    for thr in np.arange(1, 15, 0.5):
        on = alarms(score[a0:b0], thr); y = lab[a0:b0]
        fa = (on & (y == 0)).sum() / FPS
        if all(on[s:e].any() for s, e in events(y)) and (best is None or fa < best[1]):
            best = (float(thr), fa)
    on = alarms(score, best[0]); al = {"기준 z (잔디밭에서 고름)": best[0]}
    for a, b, nm in sc:
        y, o = lab[a:b], on[a:b]; d, miss = [], 0
        for s, e in events(y):
            k = np.nonzero(o[max(0, s - 30):e])[0]
            if len(k): d.append(round((k[0] - min(30, s)) / FPS, 2))
            else: miss += 1
        al[nm] = {"이상 장면": len(events(y)), "놓침": miss, "감지 지연 초(음수 = 정답 글자보다 먼저)": d,
                  "헛경보 초": round(float((o & (y == 0)).sum() / FPS), 1), "평소 구간 초": round(float((y == 0).sum() / FPS), 1)}
    out = {"AUC": res, "경보": al}
    (OUT / "eval_relative.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "eval"
    if cmd == "detect":
        detect()
    elif cmd == "labels":
        l = labels(); print("이상 프레임", int(l.sum()), "/", len(l)); print([i for i in range(1, len(l)) if l[i] != l[i - 1]])
    else:
        evaluate(); evaluate_relative()
