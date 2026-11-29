"""
압사 위험 징후: DM-Count 밀도 + 광류 속도로 바닥 칸마다 '군중 압력'과 주 이동경로 (CPU, 학습 없음) → results/pressure/

근거: Helbing, Johansson, Al-Abideen, "The Dynamics of Crowd Disasters: An Empirical Study", Phys. Rev. E 75, 046109 (2007)
  (2006년 메카 성지순례 압사 사고 영상 분석, arXiv physics/0701203)
  - "pressure" P(r) = ρ(r) · Var_r(V),  Var_r(V) = ⟨[V(r,t) − U(r)]²⟩_t,  U(r) = ⟨V(r,t)⟩_t  (밀도 × 그 자리 속도의 흔들림)
  - 시간별 P(t) = ρ(t) · Var_t(V),  Var_t(V) = ⟨[V(r,t) − ⟨V⟩_r]²⟩_r  (구역 평균 밀도 × 사람들 속도가 서로 얼마나 다른지)
  - '난류' 군중(밀려 넘어지는 단계)은 P가 0.02/s²를 넘을 때 시작, 사고는 그 약 10분 뒤. 단 이 값은 측정 반경 R에 따라 달라진다고 논문이 밝힘
    → 우리 칸 크기(2m)·영상에서 그대로 맞는 값은 아님: '참고 기준'으로만 씀
  - 또 하나의 징후: 평균 흐름(명/m/s)이 0.8 아래로 떨어지면 stop-and-go 파동 (사고 30분 이상 전)
방법:
  1. DM-Count 밀도 지도(0.4초마다) → 화소마다 '발 위치'(머리 크기 직선으로 머리 폭 × FOOT만큼 아래)를 바닥 좌표(m)로 → 2m 칸 밀도 ρ(명/㎡)
  2. Farneback 광류(0.08초 간격) → 같은 화소의 발 위치가 바닥에서 얼마나 움직였나 → 칸마다 밀도로 가중 평균한 속도 V (m/s)
  3. 칸마다 P = ρ·Var, 시간별 P(t), 평균 흐름 Q = ρ·|V|, 주 이동경로(칸 평균 속도 화살표)
  4. 확인: 광류로 잰 칸 속도 vs 정답 추적(HT21 gt)으로 잰 같은 칸·같은 시각 속도
사용법: python src/crowd_pressure.py [영상=HT21-03] [초=40]
"""
import sys, json, pathlib, time
import numpy as np, cv2

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cvio import imread
import crowd_flow as cf
from hybrid_count import head_size_line
from crowd_alarm import Floor

FPS, GAP, DM_EVERY, CELL, FOOT, STEP_PX = 25, 2, 10, 2.0, 4.8, 8
P_CRIT, Q_CRIT = 0.02, 0.8
OUT = ROOT / "results/pressure"


def foot_grid(H, W, size_fn, floor):
    """STEP_PX 간격 화소 → (바닥 좌표 m, 칸 번호) — 그 화소가 머리라면 발은 머리 폭 × FOOT 아래"""
    ys, xs = np.mgrid[STEP_PX // 2:H:STEP_PX, STEP_PX // 2:W:STEP_PX]
    px = np.c_[xs.ravel(), ys.ravel()].astype(float)
    feet = px + np.c_[np.zeros(len(px)), FOOT * size_fn(px[:, 1])]
    fm = floor.to_floor(feet)
    nx, ny = int(np.ceil(floor.w / CELL)), int(np.ceil(floor.d / CELL))
    ok = (fm[:, 0] >= 0) & (fm[:, 0] < floor.w) & (fm[:, 1] >= 0) & (fm[:, 1] < floor.d)
    cid = np.full(len(px), -1); cid[ok] = (fm[ok, 0] // CELL).astype(int) * ny + (fm[ok, 1] // CELL).astype(int)
    return px, fm, cid, nx, ny


def run(name="HT21-03", secs=40, model="head_general"):
    seq = ROOT / "data/ht21/HT21/train" / name; frames = sorted((seq / "img1").glob("*.jpg"))[: int(secs * FPS) + GAP]
    cfg = json.loads((seq / "img1.floor.json").read_text(encoding="utf-8")); floor = Floor(np.array(cfg["floor"], float), cfg["size"])
    dets = np.load(ROOT / f"results/pseudo/{model}/{name}.npz", allow_pickle=True)["dets"]
    allb = np.concatenate([d[d[:, 4] >= 0.3, :4] for d in dets[:100:5]])        # 머리 크기 직선은 우리 머리 탐지로 (설치 때 자동 측정)
    size_fn = head_size_line(allb)
    img0 = imread(str(frames[0])); H, W = img0.shape[:2]
    px, fm, cid, nx, ny = foot_grid(H, W, size_fn, floor); nc = nx * ny
    area = np.array([min(CELL, floor.w - (c // ny) * CELL) * min(CELL, floor.d - (c % ny) * CELL) for c in range(nc)])
    dev = "cpu"; dm = cf.load_dm(dev)
    rho_t, V_t, times = [], [], []; den = None; t0 = time.time()
    for k in range(0, len(frames) - GAP, GAP):
        a = imread(str(frames[k])); b = imread(str(frames[k + GAP]))
        if k % DM_EVERY == 0 or den is None:
            den = cf.density(dm, a, dev)
        fl = cf.flow(a, b)
        d = den[px[:, 1].astype(int), px[:, 0].astype(int)] * STEP_PX * STEP_PX       # 화소 묶음마다 사람 수
        mv = fl[px[:, 1].astype(int), px[:, 0].astype(int)]
        p2 = px + mv; feet2 = p2 + np.c_[np.zeros(len(p2)), FOOT * size_fn(p2[:, 1])]
        v = (floor.to_floor(feet2) - fm) * FPS / GAP                                   # 바닥 위 속도 m/s
        ok = cid >= 0
        rho = np.bincount(cid[ok], d[ok], nc) / area
        wsum = np.bincount(cid[ok], d[ok], nc) + 1e-9
        V = np.stack([np.bincount(cid[ok], d[ok] * v[ok, j], nc) / wsum for j in (0, 1)], 1)
        rho_t.append(rho); V_t.append(V); times.append(k / FPS)
        if k % 100 == 0:
            print(f"  {k / FPS:4.1f}초  ({time.time() - t0:.0f}초 걸림)", flush=True)
    rho_t, V_t, times = np.array(rho_t), np.array(V_t), np.array(times)          # [T, 칸], [T, 칸, 2]
    busy = rho_t.mean(0) > 0.3                                                      # 사람이 거의 없는 칸은 속도가 의미 없음
    # 1초 이동 평균한 속도로 분산을 잼 (광류 한 쌍(0.08초)의 잡음이 분산을 부풀리지 않게)
    w = int(FPS / GAP)
    Vs = np.array([V_t[max(0, i - w + 1): i + 1].mean(0) for i in range(len(V_t))])
    U = Vs.mean(0); var_r = ((Vs - U) ** 2).sum(-1).mean(0)
    P_r = rho_t.mean(0) * var_r
    P_t = []
    for i in range(len(Vs)):
        m = busy & (rho_t[i] > 0)
        if m.sum() < 3:
            P_t.append(0); continue
        vv = Vs[i, m]; P_t.append(float(rho_t[i, m].mean() * ((vv - vv.mean(0)) ** 2).sum(-1).mean()))
    P_t = np.array(P_t); Q_t = np.array([(rho_t[i, busy] * np.linalg.norm(Vs[i, busy], axis=1)).mean() for i in range(len(Vs))])
    res = {"영상": name, "초": float(times[-1] + GAP / FPS), "칸": f"{nx}×{ny} ({CELL}m)", "사람 있는 칸": int(busy.sum()),
           "구역 밀도 평균·최대 (명/㎡)": [round(float(rho_t[:, busy].mean()), 2), round(float(rho_t[:, busy].max()), 2)],
           "P(r) 칸별 최대 (1/s²)": round(float(P_r[busy].max()), 4), "P(r) 칸별 중앙값": round(float(np.median(P_r[busy])), 4),
           "P(t) 최대 / 중앙값": [round(float(P_t.max()), 4), round(float(np.median(P_t)), 4)],
           f"P(t)가 {P_CRIT} 넘은 시간(초)": round(float((P_t > P_CRIT).sum() * GAP / FPS), 1),
           "평균 흐름 Q (명/m/s) 최소·중앙값": [round(float(Q_t.min()), 2), round(float(np.median(Q_t)), 2)],
           f"Q < {Q_CRIT} 시간(초, stop-and-go 참고)": round(float((Q_t < Q_CRIT).sum() * GAP / FPS), 1)}
    res["확인: 광류 칸 속도 vs 정답 추적"] = check_speed(seq, floor, times, V_t, busy, nx, ny)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{name}_series.npz", rho=rho_t, V=V_t, t=times, P_t=P_t, Q_t=Q_t, P_r=P_r, U=U, busy=busy, nx=nx, ny=ny)
    (OUT / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    plot(name, floor, times, P_t, Q_t, P_r, U, busy, nx, ny, img0)
    print(json.dumps(res, ensure_ascii=False, indent=1))


def check_speed(seq, floor, times, V_t, busy, nx, ny):
    """정답 추적 박스(머리)로 같은 칸·같은 시각의 평균 속도를 재서 광류 속도와 비교"""
    g = np.loadtxt(seq / "gt/gt.txt", delimiter=","); g = g[g[:, 6] == 1]
    def feet(r):
        return floor.to_floor(np.c_[r[:, 2] + r[:, 4] / 2, r[:, 3] + r[:, 5] + FOOT * r[:, 5]])
    errs, fl_sp, gt_sp, cosv = [], [], [], []
    for i, t in enumerate(times):
        f = int(round(t * FPS)) + 1
        a = g[g[:, 0] == f]; b = g[g[:, 0] == f + FPS]                       # 1초 뒤 같은 ID
        ids = np.intersect1d(a[:, 1], b[:, 1])
        if not len(ids):
            continue
        A = a[np.isin(a[:, 1], ids)]; B = b[np.isin(b[:, 1], ids)]; A = A[np.argsort(A[:, 1])]; B = B[np.argsort(B[:, 1])]
        pa, pb = feet(A), feet(B); v = pb - pa
        ok = (pa[:, 0] >= 0) & (pa[:, 0] < floor.w) & (pa[:, 1] >= 0) & (pa[:, 1] < floor.d)
        c = (pa[ok, 0] // CELL).astype(int) * ny + (pa[ok, 1] // CELL).astype(int); v = v[ok]
        j = min(len(times) - 1, i + int(FPS / GAP / 2))                       # 광류는 같은 1초 구간 평균
        Vf = V_t[i: i + int(FPS / GAP)].mean(0)
        for cc in np.unique(c):
            if not busy[cc] or (c == cc).sum() < 3:
                continue
            vg = v[c == cc].mean(0); vf = Vf[cc]
            errs.append(np.linalg.norm(vg - vf)); gt_sp.append(np.linalg.norm(vg)); fl_sp.append(np.linalg.norm(vf))
            if np.linalg.norm(vg) > 0.3:
                cosv.append(vg @ vf / (np.linalg.norm(vg) * np.linalg.norm(vf) + 1e-9))
    errs = np.array(errs)
    return {"비교 (칸, 시각) 수": len(errs), "정답 칸 속도 중앙값 m/s": round(float(np.median(gt_sp)), 2),
            "광류 칸 속도 중앙값 m/s": round(float(np.median(fl_sp)), 2), "속도 차이 중앙값 m/s": round(float(np.median(errs)), 3),
            "방향 차이 중앙값 °": round(float(np.degrees(np.arccos(np.clip(np.median(cosv), -1, 1)))), 1),
            "속도 크기 상관": round(float(np.corrcoef(gt_sp, fl_sp)[0, 1]), 3)}


def plot(name, floor, times, P_t, Q_t, P_r, U, busy, nx, ny, img0):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw={"width_ratios": [1.6, 1, 1]})
    ax[0].plot(times, P_t, color="#c0392b", lw=1.6, label="군중 압력 P(t)")
    ax[0].axhline(P_CRIT, color="#7f8c8d", ls="--", lw=1, label=f"논문 난류 기준 {P_CRIT}/s² (참고)")
    ax[0].set_xlabel("시간 (초)"); ax[0].set_ylabel("P (1/s²)"); ax[0].legend(loc="upper left"); ax[0].grid(alpha=.3)
    a2 = ax[0].twinx(); a2.plot(times, Q_t, color="#2c7fb8", lw=1, alpha=.7); a2.set_ylabel("평균 흐름 Q (명/m/s)", color="#2c7fb8")
    ax[0].set_title(f"{name} 시간별 군중 압력·흐름")
    Pm = np.where(busy, P_r, np.nan).reshape(nx, ny).T
    im = ax[1].imshow(Pm, origin="upper", extent=[0, floor.w, floor.d, 0], cmap="Reds"); fig.colorbar(im, ax=ax[1], label="P(r) (1/s²)")
    ax[1].set_title("칸별 군중 압력 P(r)"); ax[1].set_xlabel("가로 (m)"); ax[1].set_ylabel("깊이 (m, 위가 먼 쪽)")
    xs = (np.arange(nx) + 0.5) * CELL; ys = (np.arange(ny) + 0.5) * CELL; X, Y = np.meshgrid(xs, ys)
    Uc = U.reshape(nx, ny, 2).transpose(1, 0, 2); B = busy.reshape(nx, ny).T
    sp = np.linalg.norm(Uc, axis=-1)
    ax[2].quiver(X[B], Y[B], Uc[..., 0][B], Uc[..., 1][B], sp[B], cmap="viridis", angles="xy", scale_units="xy", scale=0.5)
    ax[2].set_xlim(0, floor.w); ax[2].set_ylim(floor.d, 0); ax[2].set_aspect("equal")
    ax[2].set_title("주 이동경로 (칸 평균 속도, 화살표 1m = 0.5m/s)"); ax[2].set_xlabel("가로 (m)")
    fig.tight_layout(); fig.savefig(OUT / f"{name}_pressure.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    a = sys.argv[1:]
    run(a[0] if a else "HT21-03", float(a[1]) if len(a) > 1 else 40)
