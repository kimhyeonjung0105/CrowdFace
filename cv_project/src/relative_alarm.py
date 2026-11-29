"""
상대 기준 경보: '그 카메라의 처음 BASE초(평소)' 대비 z점수로 판단 (UMN에서 AUC 0.975, eval_umn.py 2판) → HT21-03 적용 (CPU)

왜: 절대 기준은 장면마다 안 맞았음 — 군중 압력(정답 추적으로도 평범한 교차로가 논문 기준의 17배), UMN 뛰기 기준(AUC 0.51).
     → 장면 신호는 '평소보다 얼마나 달라졌나'로, 사람 신호는 '평소 사람들 속도 분포 밖인가'로 본다.
장면 신호 (프레임마다, 0.5초 평균): ① 평균 속도 ② 3초 안 사람 수 감소(흩어짐) ③ 군중 압력 P(t)(추적 속도 기준)
   z = (값 − 평소 평균) / 평소 표준편차, 경보 = max z ≥ Z_ALARM이 0.5초 (UMN 잔디밭에서 고른 8.5 그대로)
사람 신호: 뛰기 = 속도가 평소 사람들 속도의 중앙값 + K·MAD 이상이 1초 (MAD = 중앙값 절대 편차, 튀는 값에 강함)
평가: HT21-03은 평범한 장면 → 경보가 나면 헛경보. 정답 추적과 우리 추적(head_general + IDTracker) 둘 다
사용법: python src/relative_alarm.py
"""
import sys, json, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import head_track as H, abnormal as A

FPS, BASE, Z_ALARM, K = 25, 10, 8.5, 6.0
OUT = ROOT / "results/relative_alarm"


def scene_series(tracks, floor, rho):
    """프레임마다 평균 속도·사람 수·P(t), 사람별 속도"""
    bh = A.Behavior(floor); ms, cnt, P, per = [], [], [], []
    nx, ny = int(np.ceil(floor.w / 2)), int(np.ceil(floor.d / 2))
    for f, tr in enumerate(tracks):
        tr = [(i, b) for i, b in tr if A.in_roi(floor, b)]
        info, _ = bh.step(f, tr); cnt.append(len(tr))
        pv = [(p, v) for p, v in info.values() if v is not None]
        sp = np.array([np.linalg.norm(v) for _, v in pv]); per.append({i: np.linalg.norm(v) for i, (p, v) in info.items() if v is not None})
        ms.append(sp.mean() if len(sp) else np.nan)
        if len(pv) >= 10:
            pos = np.array([p for p, _ in pv]); V = np.array([v for _, v in pv])
            c = (pos[:, 0] // 2).astype(int).clip(0, nx - 1) * ny + (pos[:, 1] // 2).astype(int).clip(0, ny - 1)
            k = min(len(rho) - 1, f // 2); vals = [rho[k, cc] * ((V[c == cc] - V[c == cc].mean(0)) ** 2).sum(1).mean() for cc in np.unique(c) if (c == cc).sum() >= 3]
            P.append(np.mean(vals) if vals else np.nan)
        else:
            P.append(np.nan)
    return np.array(ms), np.array(cnt, float), np.array(P), per


def ffill(x):
    x = x.copy()
    for i in range(1, len(x)):
        if np.isnan(x[i]): x[i] = x[i - 1]
    return np.nan_to_num(x)


def evaluate(tracks, floor, rho):
    ms, cnt, P, per = scene_series(tracks, floor, rho)
    sm = lambda x: np.convolve(ffill(x), np.ones(FPS // 2) / (FPS // 2), "same")
    W = 3 * FPS
    drop = np.array([1 - cnt[i] / max(cnt[max(0, i - W):i + 1].max(), 1) for i in range(len(cnt))])
    b = slice(0, BASE * FPS); out = {}; zs = {}
    for nm, x in (("평균 속도", sm(ms)), ("사람 수 감소", sm(drop)), ("군중 압력 P", sm(P))):
        # 사람 수 감소는 표준편차 하한 0.1: 평소 10초 동안 사람 수가 거의 안 변하면(교차로 HT21-03 0.015) 신호 바뀔 때의
        # 자연스러운 30~40% 감소도 z가 20을 넘어 헛경보가 남. UMN은 평소 표준편차가 이미 0.1 이상이라 결과 그대로(AUC 0.975)
        sd = max(x[b].std(), 0.1) if nm == "사람 수 감소" else x[b].std() + 1e-6
        z = (x - x[b].mean()) / sd; zs[nm] = z
        after = z[BASE * FPS:]
        out[nm] = {"평소 평균": round(float(x[b].mean()), 3), "이후 z 최대": round(float(after.max()), 1), "이후 z 중앙값": round(float(np.median(after)), 1)}
    zmax = np.max(np.stack(list(zs.values())), 0)
    on = np.zeros(len(zmax), bool); k = 0
    for i, v in enumerate(zmax):
        k = k + 1 if v >= Z_ALARM else 0; on[i] = k >= FPS // 2
    out["장면 경보 (max z ≥ %.1f, 0.5초)" % Z_ALARM] = {"헛경보 초": round(float(on[BASE * FPS:].sum() / FPS), 1), "판단 구간 초": (len(on) - BASE * FPS) / FPS,
                                                     "어떤 신호 때문": {nm: round(float(((zs[nm] >= Z_ALARM) & on)[BASE * FPS:].sum() / FPS), 1) for nm in zs}}
    base_sp = np.array([v for d in per[:BASE * FPS] for v in d.values()])
    med = np.median(base_sp); mad = np.median(np.abs(base_sp - med)) * 1.4826; thr = med + K * mad
    run = {}; ppl = set()
    for f, d in enumerate(per):
        for i, v in d.items():
            run[i] = run.get(i, 0) + 1 if v >= thr else 0
            if f >= BASE * FPS and run[i] >= FPS:
                ppl.add(i)
    out["사람 뛰기 (상대 기준)"] = {"평소 속도 중앙값 m/s": round(float(med), 2), "기준 = 중앙값 + %.0f·MAD m/s" % K: round(float(thr), 2), "경보 사람 수": len(ppl)}
    return out, zs


def main():
    seq, floor, dets = A.load("HT21-03"); n = len(dets); gt = H.load_gt(seq)
    rho = np.load(ROOT / "results/pressure/HT21-03_series.npz")["rho"]          # crowd_pressure.py가 만든 DM-Count 칸 밀도
    t = H.IDTracker(); mine = [t.update(d) for d in dets]
    res = {}
    res["정답 추적"], zg = evaluate([gt.get(f + 1, []) for f in range(n)], floor, rho)
    res["우리 추적"], zm = evaluate(mine, floor, rho)
    res["설정"] = dict(평소=f"처음 {BASE}초", Z_ALARM=Z_ALARM, K=K)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "HT21-03.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 2, figsize=(14, 4), sharey=True); tt = np.arange(n) / FPS
    for a, (nm, zs) in zip(ax, (("정답 추적", zg), ("우리 추적", zm))):
        for k, z in zs.items():
            a.plot(tt, z, lw=1.2, label=k)
        a.axhline(Z_ALARM, color="k", ls="--", lw=1, label=f"경보 기준 z {Z_ALARM}"); a.axvspan(0, BASE, color="#ccc", alpha=.4, label="평소(기준) 구간")
        a.set_title(f"HT21-03 {nm}: 평소 대비 z점수"); a.set_xlabel("시간 (초)"); a.grid(alpha=.3)
    ax[0].set_ylabel("z"); ax[1].legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "HT21-03_z.png", dpi=110)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
