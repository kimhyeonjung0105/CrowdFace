"""원근 변환 보정: 횡단보도 줄무늬(알려진 간격) + 지도에서 잰 각도로 바닥의 실제 m 크기를 다시 재고, 오차 범위를 계산.

사용법: python src/measure_floor.py            (HT21-03, CPU만, 약 2분)
결과:   results/check_floor/HT21-03_calib.json, HT21-03_calib_birdseye.jpg

왜 이렇게 했나
- 바닥 설정(img1.floor.json)의 '가로 10m × 세로 28m'는 눈대중이었다. homography.py 계산은 맞지만 넣는 값이 틀리면 ㎡당 밀도가 통째로 틀린다.
- 바닥에서 크기를 아는 것 = 횡단보도 줄무늬. 일본 규격: 줄 폭 45cm, 간격 45~50cm(2024년 개정 전) → 한 주기 0.90~0.95m.
  위성 사진(구글 지도)에서도 시부야 교차로 횡단보도 5개의 줄 주기가 모두 같았다(14.8px) → 대각선 횡단보도도 같은 규격.
- 방법
  1) 1,000프레임의 '80번째 백분위' 밝기로 배경을 만든다: 사람(어두운 옷)이 지나간 자리보다 흰 줄이 밝으므로 줄만 남는다.
  2) 지금 설정으로 위에서 본 그림을 만들고 2m×3m 조각마다 2차원 푸리에 변환 → 줄무늬 주파수 벡터 k (방향·간격).
  3) 실제 바닥 = 지금 바닥 좌표에 '보정 변환 G'를 한 번 더 씌운 것. G = [[a, sh, 0], [0, b, 0], [g, h, 1]]
     (a·b 가로세로 배율, sh 기울어짐, g·h 원근 보정. 회전·이동은 넓이와 상관없어 고정)
     조각마다 줄 간격이 정확히 p(0.925m)가 되도록 G를 맞춘다(Levenberg–Marquardt, 직접 구현).
  4) 줄 간격만으로는 한 방향(가로세로 비율 vs 기울어짐)이 안 정해진다 → 지도에서 잰
     '카메라 앞 횡단보도와 대각선 횡단보도의 줄 방향 차이 43.1°'를 조건으로 넣는다.
  5) 확인: 맨홀(원)은 계산에 안 썼는데 새 설정으로 펴면 원에 가까워야 한다.
- 오차 범위 = 원인별로 값을 바꿔 다시 계산해 본 변화량을 제곱합의 제곱근(RSS)으로 합침.
"""
import json, pathlib, sys
import numpy as np, cv2
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from homography import find_homography, apply_homography
from cvio import imread, imwrite

SEQ = "HT21-03"
P_STRIPE = (0.90, 0.925, 0.95)   # 줄 한 주기(m): 규격 범위 양 끝과 가운데
MAP_DELTA = 43.1                 # 구글 지도 위성 사진(2026-11-25 캡처)에서 FFT로 잰 줄 방향 차이(°): 대각선 59.7° − 카메라 앞(지도 아래쪽) 16.6°
MAP_DELTA_ERR = 1.0              # 각도 측정 오차(°)
MANHOLE_PX = (835, 426, 105, 22) # 맨홀 안쪽 어두운 원이 있는 영역 (x, y, 폭, 높이), 배경 사진 기준
OUT = ROOT / "results/check_floor"


def background(d):
    """사람이 지워진 배경: 프레임 8장마다 1장(125장)의 80번째 백분위 밝기"""
    f = OUT / f"{SEQ}_bg_p80.png"
    if not f.exists():
        fs = sorted((d / "img1").glob("*.jpg"))[::8]
        st = np.stack([cv2.cvtColor(imread(str(p)), cv2.COLOR_BGR2GRAY) for p in fs])
        imwrite(str(f), np.percentile(st, 80, axis=0).astype(np.uint8))
    return cv2.cvtColor(imread(str(f)), cv2.COLOR_BGR2GRAY).astype(np.float32)


def k_field(top, s, P=300, N=1024, step=50):
    """위에서 본 그림을 P×P 조각으로 나눠 조각마다 줄무늬 주파수 벡터(주기/m)를 찾음. 피크는 포물선 보간으로 한 칸보다 정밀하게"""
    win = np.outer(np.hanning(P), np.hanning(P))
    f = np.fft.fftshift(np.fft.fftfreq(N, 1 / s)); df = f[1] - f[0]
    kx, ky = np.meshgrid(f, f); kr = np.hypot(kx, ky)
    mask = (kr > 0.8) & (kr < 2.2) & (kx > 0)           # 주기 0.45~1.25m만, 반대 부호 쌍둥이 피크는 버림
    par = lambda a, b, c: 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) else 0.0
    rows = []
    for y0 in range(0, top.shape[0] - P + 1, step):
        for x0 in range(0, top.shape[1] - P + 1, step):
            p = top[y0:y0 + P, x0:x0 + P]
            if (p == 0).mean() > 0.002:                     # 화면 밖이 섞인 조각
                continue
            p = (p - p.mean()) * win
            F = np.abs(np.fft.fftshift(np.fft.fft2(p, (N, N))))
            i, j = np.unravel_index(np.argmax(F * mask), F.shape)
            L = np.log(F + 1e-9)
            k = (f[j] + par(L[i, j - 1], L[i, j], L[i, j + 1]) * df, f[i] + par(L[i - 1, j], L[i, j], L[i + 1, j]) * df)
            q = F[i, j] / np.sqrt((p ** 2).sum()) / P        # 줄무늬가 얼마나 뚜렷한가
            rows.append(((x0 + P / 2) / s, (y0 + P / 2) / s, *k, q))
    return np.array(rows)


def G(x, u):
    a, b, sh, g, h = x[:5]
    w = 1 + g * u[:, 0] + h * u[:, 1]
    return np.c_[(a * u[:, 0] + sh * u[:, 1]) / w, b * u[:, 1] / w]


def jac(x, u, e=1e-4):
    """G의 야코비안 (점마다 2×2, 열 = d/du, d/dv)"""
    J0 = (G(x, u + [e, 0]) - G(x, u - [e, 0])) / (2 * e)
    J1 = (G(x, u + [0, e]) - G(x, u - [0, e])) / (2 * e)
    return np.stack([J0, J1], 2)


def fit(fams, p, delta):
    """fams: [(위치 u, 잰 k)] 횡단보도별. 실제 바닥에서 줄 방향 θ, 간격 p인 줄무늬는 지금 좌표에서 k_u = Jᵀ k_m 으로 보인다."""
    def res(x):
        out = []
        for (U, K), th in zip(fams, x[5:]):
            km = np.array([np.cos(th), np.sin(th)]) / p
            kp = np.einsum("nij,i->nj", jac(x, U), km)
            kp *= np.sign((kp * K).sum(1))[:, None]
            out.append(((kp - K) / np.linalg.norm(K, axis=1)[:, None]).ravel())
        out.append([100 * (x[6] - x[5] - np.radians(delta))])   # 지도 각도 조건 (강하게)
        return np.concatenate(out)
    x = np.array([1, 1, 0, 0, 0, np.radians(12), np.radians(53)], float); lam = 1e-3
    for _ in range(300):                                          # Levenberg–Marquardt
        r0 = res(x)
        J = np.stack([(res(x + dx) - r0) / 1e-6 for dx in np.eye(len(x)) * 1e-6], 1)
        A, gv = J.T @ J, J.T @ r0
        while lam < 1e8:
            st = np.linalg.solve(A + lam * np.diag(np.diag(A)) + np.eye(len(x)) * 1e-12, -gv)
            if (res(x + st) ** 2).sum() < (r0 ** 2).sum():
                x += st; lam /= 3; break
            lam *= 5
        if lam >= 1e8 or np.abs(st).max() < 1e-10:
            break
    return x


def periods(x, U, K):
    """조각마다 잰 줄무늬를 보정된 바닥(m)에서 본 간격"""
    return np.array([1 / np.linalg.norm(np.linalg.solve(J.T, k)) for J, k in zip(jac(x, U), K)])


def area(C):
    return 0.5 * abs(np.dot(C[:, 0], np.roll(C[:, 1], 1)) - np.dot(C[:, 1], np.roll(C[:, 0], 1)))


def manhole_points(bg):
    x0, y0, w, h = MANHOLE_PX
    up = cv2.resize(bg[y0:y0 + h, x0:x0 + w], None, fx=8, fy=8, interpolation=cv2.INTER_CUBIC)
    m = (up < 152).astype(np.uint8); m[:4] = 0
    _, lab = cv2.connectedComponents(m)
    k = lab[8 * 8, up.shape[1] // 2]                      # 맨홀 가운데(영역 위에서 8px, 가로 가운데)의 어두운 덩어리
    cnt, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    (cx, cy), (A, B), an = cv2.fitEllipse((cnt[0][:, 0, :] / 8 + [x0, y0]).astype(np.float32))
    t = np.linspace(0, 2 * np.pi, 72, endpoint=False); an = np.radians(an)
    return np.c_[cx + A / 2 * np.cos(t) * np.cos(an) - B / 2 * np.sin(t) * np.sin(an),
                 cy + A / 2 * np.cos(t) * np.sin(an) + B / 2 * np.sin(t) * np.cos(an)], min(A, B) / max(A, B)


def main():
    d = ROOT / "data/ht21/HT21/train" / SEQ
    # 보정은 예전 눈대중 설정(10m×28m) 위에서 한다: 조각 고르는 기준(깊이 23m 이상, 각도 12°·53°)이 그 좌표 기준
    cfg = json.loads((d / "img1.floor.v1_10x28.json").read_text(encoding="utf-8"))
    W, D = cfg["size"]
    quad_m = np.float64([[0, 0], [W, 0], [W, D], [0, D]])
    H = find_homography(np.float32(cfg["floor"]), np.float32(quad_m))
    OUT.mkdir(parents=True, exist_ok=True)
    bg = background(d)
    s = 100
    top = cv2.warpPerspective(bg, np.diag([s, s, 1.0]) @ H, (int(W * s), int(D * s)), flags=cv2.INTER_CUBIC)
    r = k_field(top, s)
    ang = np.degrees(np.arctan2(r[:, 3], r[:, 2])); good = r[:, 4] > 0.3
    f1 = good & (r[:, 1] >= 23) & (abs(ang - 12) < 6)            # 카메라 앞 횡단보도
    f2 = good & (r[:, 1] < 17.5) & (abs(ang - 53) < 6)           # 대각선 횡단보도
    fams = [(r[f1][:, :2], r[f1][:, 2:4]), (r[f2][:, :2], r[f2][:, 2:4])]
    raw = np.r_[1 / np.hypot(*r[f2][:, 2:4].T)]
    print(f"줄무늬 조각: 앞 {f1.sum()}개, 대각선 {f2.sum()}개 | 지금 설정에서 대각선 줄 간격 {raw.min():.2f}~{raw.max():.2f}m "
          f"(편차 {raw.std() / raw.mean():.1%}, 실제는 일정해야 함)")

    def run(p, delta):
        x = fit(fams, p, delta)
        C = G(x, quad_m)
        return x, C, area(C)

    x, C, A0 = run(P_STRIPE[1], MAP_DELTA)
    per = np.r_[periods(x, *fams[0]), periods(x, *fams[1])] / P_STRIPE[1]
    mp, ratio_img = manhole_points(bg)
    mX = G(x, apply_homography(H, mp)); rr = np.linalg.norm(mX - mX.mean(0), axis=1)

    # ---- 오차 예산 ----
    A_lo, A_hi = run(P_STRIPE[0], MAP_DELTA)[2], run(P_STRIPE[2], MAP_DELTA)[2]
    A_d1, A_d2 = run(P_STRIPE[1], MAP_DELTA - MAP_DELTA_ERR)[2], run(P_STRIPE[1], MAP_DELTA + MAP_DELTA_ERR)[2]
    e_p = (A_hi - A_lo) / 2 / A0                                  # 규격 범위
    e_d = abs(A_d2 - A_d1) / 2 / A0                               # 지도 각도 ±1°
    e_fit = 2 * per.std() / np.sqrt(len(per))                     # 조각 평균의 통계 오차 (길이 → 넓이 ×2)
    e_shape = 2 * abs(np.median(periods(x, *fams[0])) - np.median(periods(x, *fams[1]))) / P_STRIPE[1]  # 두 횡단보도가 서로 어긋난 정도
    e_area = np.sqrt(e_p ** 2 + e_d ** 2 + e_fit ** 2 + e_shape ** 2)
    e_cell = np.sqrt(e_p ** 2 + e_d ** 2 + (2 * per.std()) ** 2)  # 2m 칸 하나: 위치별 남은 줄 간격 편차가 그대로 들어감
    side = lambda i, j: float(np.linalg.norm(C[i] - C[j]))
    res = {
        "seq": SEQ, "old_size_m": [W, D], "old_area_m2": W * D,
        "new_sides_m": {"top": side(0, 1), "bottom": side(3, 2), "left": side(0, 3), "right": side(1, 2)},
        "new_area_m2": A0, "area_range_m2": [A0 * (1 - e_area), A0 * (1 + e_area)],
        "density_factor": W * D / A0, "density_factor_range": [W * D / (A0 * (1 + e_area)), W * D / (A0 * (1 - e_area))],
        "error_budget_area": {"stripe_standard_0.90-0.95m": e_p, "map_angle_±1deg": e_d, "fit_statistics": e_fit,
                              "two_crosswalks_disagree": e_shape, "total_RSS": e_area, "per_2m_cell": e_cell,
                              "not_included": "바닥 경사, 렌즈 왜곡 (재지 못함)"},
        "check_stripe_period_spread_after": float(per.std()),
        "check_stripe_period_spread_before": float(raw.std() / raw.mean()),
        "check_manhole_image_ratio": float(ratio_img),
        "check_manhole_roundness_after": float(rr.std() / rr.mean()),
        "correction_G": x[:5].tolist(), "stripe_dirs_deg": np.degrees(x[5:]).tolist(),
        "assumptions": {"stripe_period_m": P_STRIPE, "map_delta_deg": MAP_DELTA},
    }
    # 새 바닥 설정: 실제로 직사각형인 구역(가로축 = 카메라 앞 횡단보도 방향, 2m 칸이 딱 떨어지게 짝수 m)을
    # 화면 안(x 40~1880, y 190~1015)에서 가장 넓게 고르고 화면 좌표 4점으로 되돌림 → img1.floor.json 형식 그대로 씀
    t = -x[5]
    R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    Gm = np.array([[x[0], x[2], 0], [0, x[1], 0], [x[3], x[4], 1]])
    Mi = np.linalg.inv(R @ Gm @ H)
    best = None
    for Wn in range(8, 20, 2):
        for Dn in range(20, 40, 2):
            for x0 in np.arange(-5, 15, 0.5):
                for y0 in np.arange(-5, 10, 0.5):
                    I = apply_homography(Mi, np.float64([[x0, y0], [x0 + Wn, y0], [x0 + Wn, y0 + Dn], [x0, y0 + Dn]]))
                    if I[:, 0].min() < 40 or I[:, 0].max() > 1880 or I[:, 1].min() < 190 or I[:, 1].max() > 1015:
                        continue
                    if best is None or Wn * Dn > best[0] or (Wn * Dn == best[0] and I[:, 1].max() > best[2][:, 1].max()):
                        best = (Wn * Dn, (Wn, Dn), I)
    res["suggested_floor"] = {"floor": best[2].round(1).tolist(), "size": list(best[1])}
    print(f"새 바닥 설정(실제 직사각형): {best[1][0]}m × {best[1][1]}m, 화면 4점 {res['suggested_floor']['floor']}")
    json.dump(res, open(OUT / f"{SEQ}_calib.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"새 바닥: 위 {res['new_sides_m']['top']:.1f}m · 아래 {res['new_sides_m']['bottom']:.1f}m · 왼쪽 {res['new_sides_m']['left']:.1f}m · 오른쪽 {res['new_sides_m']['right']:.1f}m")
    print(f"넓이 {A0:.0f}㎡ (범위 {res['area_range_m2'][0]:.0f}~{res['area_range_m2'][1]:.0f}, ±{e_area:.1%}) | 예전 {W * D}㎡ → 밀도 ×{res['density_factor']:.2f} "
          f"({res['density_factor_range'][0]:.2f}~{res['density_factor_range'][1]:.2f})")
    print(f"오차 예산(넓이): 규격 ±{e_p:.1%} · 지도 각도 ±{e_d:.1%} · 통계 ±{e_fit:.1%} · 두 횡단보도 어긋남 ±{e_shape:.1%} → 합 ±{e_area:.1%} | 2m 칸 하나 ±{e_cell:.1%}")
    print(f"확인: 줄 간격 편차 {res['check_stripe_period_spread_before']:.1%} → {per.std():.1%}, 맨홀 찌그러짐 {res['check_manhole_roundness_after']:.1%} (계산에 안 씀)")

    # 보정된 위에서 본 그림 (1m = 40px, 1m 격자)
    sc = 40; lo = C.min(0) - 1; hi = C.max(0) + 1
    T = np.array([[sc, 0, -lo[0] * sc], [0, sc, -lo[1] * sc], [0, 0, 1]])
    Gm = np.array([[x[0], x[2], 0], [0, x[1], 0], [x[3], x[4], 1]])
    sz = tuple(((hi - lo) * sc).astype(int))
    img = cv2.warpPerspective(imread(str(OUT / f"{SEQ}_bg_p80.png")), T @ Gm @ H, sz)
    for v in range(int(lo[0]), int(hi[0]) + 1): cv2.line(img, (int((v - lo[0]) * sc), 0), (int((v - lo[0]) * sc), sz[1]), (0, 200, 255), 1)
    for v in range(int(lo[1]), int(hi[1]) + 1): cv2.line(img, (0, int((v - lo[1]) * sc)), (sz[0], int((v - lo[1]) * sc)), (0, 200, 255), 1)
    cv2.polylines(img, [((C - lo) * sc).astype(np.int32)], True, (0, 255, 0), 2)
    imwrite(str(OUT / f"{SEQ}_calib_birdseye.jpg"), img)
    print("저장:", OUT / f"{SEQ}_calib.json")


if __name__ == "__main__":
    main()
