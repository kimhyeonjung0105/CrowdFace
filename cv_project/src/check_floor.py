"""바닥 원근 변환(호모그래피) 설정이 맞는지 간접 검증 — 실측값이 없어서 '사람 걷는 속도'와 '위에서 본 사진'으로 확인.

사용법: python src/check_floor.py [시퀀스=HT21-03]
결과: results/check_floor/<시퀀스>_birdseye.jpg, _speed.png, .json

왜 이렇게 했나
- homography.py 계산 자체는 OpenCV와 같은 답(1e-14)이라 맞다. 틀릴 수 있는 건 '바닥 네 점'과 '가로 10m × 세로 28m'(횡단보도 줄 간격 0.9m·맨홀 모양으로 추정한 값).
- 사람은 대체로 초속 1.2~1.4m로 걷는다(보행 속도 연구에서 흔히 쓰는 값). HT21 정답에는 사람마다 추적 번호가 있으므로
  같은 사람의 발 위치를 1초 간격으로 바닥(m)에 옮겨 속도를 재면:
    · 전체 속도가 1.2~1.4m/s 근처 → 크기(축척)가 대략 맞음
    · 가까운 곳 = 먼 곳 속도 → 원근(먼 곳이 작아지는 정도)이 맞음
    · 가로로 걷는 사람 = 세로로 걷는 사람 속도 → 10m:28m 가로세로 비율이 맞음
  (뛰는 사람·멈춘 사람이 섞여 있어 '중앙값'으로 본다)
- 발 위치 = 머리 박스 아래 + 머리 높이 × 4.79 (정답 박스 기준 배수, foot_calib.py에서 잰 값)
"""
import json, pathlib, sys
import numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from homography import find_homography, apply_homography
from cvio import imread, imwrite

FOOT = 4.79
FPS = 25


def main():
    seq = sys.argv[1] if len(sys.argv) > 1 else "HT21-03"
    d = ROOT / "data/ht21/HT21/train" / seq
    cfg = json.loads((d / "img1.floor.json").read_text(encoding="utf-8"))
    W, D = cfg["size"]
    H = find_homography(np.float32(cfg["floor"]), np.float32([[0, 0], [W, 0], [W, D], [0, D]]))
    out = ROOT / "results/check_floor"; out.mkdir(parents=True, exist_ok=True)

    # 1) 위에서 본 사진 (1m = 40px) + 1m 격자
    s = 40
    Hb = np.diag([s, s, 1.0]) @ H
    img = imread(str(d / "img1/000500.jpg"))
    top = cv2.warpPerspective(img, Hb, (int(W * s), int(D * s)))
    for x in range(int(W) + 1): cv2.line(top, (x * s, 0), (x * s, int(D * s)), (0, 255, 255), 1)
    for y in range(int(D) + 1): cv2.line(top, (0, y * s), (int(W * s), y * s), (0, 255, 255), 1)
    imwrite(str(out / f"{seq}_birdseye.jpg"), top)

    # 2) 걷는 속도
    g = np.loadtxt(d / "gt/gt.txt", delimiter=","); g = g[g[:, 6] == 1]
    foot = np.c_[g[:, 2] + g[:, 4] / 2, g[:, 3] + g[:, 5] + FOOT * g[:, 5]]
    fl = apply_homography(H, foot)
    rows = []                                          # (속도 m/s, 바닥 y(깊이), |vx|, |vy|)
    for tid in np.unique(g[:, 1]):
        k = g[:, 1] == tid
        fr, p = g[k, 0], fl[k]
        o = np.argsort(fr); fr, p = fr[o], p[o]
        idx = {int(f): i for i, f in enumerate(fr)}
        for i, f in enumerate(fr):
            j = idx.get(int(f) + FPS)
            if j is None:
                continue
            a, b = p[i], p[j]
            if not (0 <= a[0] < W and 0 <= a[1] < D and 0 <= b[0] < W and 0 <= b[1] < D):
                continue
            v = b - a                                   # 1초 동안 이동 (m)
            rows.append((np.hypot(*v), (a[1] + b[1]) / 2, abs(v[0]), abs(v[1])))
    r = np.array(rows)
    walk = r[(r[:, 0] > 0.3) & (r[:, 0] < 3.0)]        # 멈춘 사람·추적 튐 제외
    res = {"all_median": float(np.median(walk[:, 0])), "n": int(len(walk))}
    print(f"전체: 걷는 속도 중앙값 {res['all_median']:.2f} m/s  (1초 구간 {len(walk):,}개, 0.3~3 m/s만)")
    # 깊이별
    bands = [(0, 7), (7, 14), (14, 21), (21, 28)]
    res["by_depth"] = {}
    for lo, hi in bands:
        k = (walk[:, 1] >= lo) & (walk[:, 1] < hi)
        if k.sum():
            res["by_depth"][f"{lo}-{hi}m"] = (float(np.median(walk[k, 0])), int(k.sum()))
            print(f"  깊이 {lo:2d}~{hi:2d}m (0=화면 위·먼 곳): {np.median(walk[k, 0]):.2f} m/s  ({k.sum():,}개)")
    # 방향별: 거의 가로로 걷는 구간 vs 거의 세로로 걷는 구간
    hor = walk[walk[:, 2] > 3 * walk[:, 3]]; ver = walk[walk[:, 3] > 3 * walk[:, 2]]
    res["horizontal"] = (float(np.median(hor[:, 0])), int(len(hor)))
    res["vertical"] = (float(np.median(ver[:, 0])), int(len(ver)))
    print(f"  가로로 걷는 사람: {res['horizontal'][0]:.2f} m/s ({len(hor):,}개) | 세로로 걷는 사람: {res['vertical'][0]:.2f} m/s ({len(ver):,}개)")
    ratio = res["horizontal"][0] / res["vertical"][0]
    res["h_over_v"] = ratio
    print(f"  가로÷세로 = {ratio:.2f} (1이면 가로세로 비율 맞음. >1이면 가로 10m가 너무 큼 또는 세로 28m가 너무 작음)")
    json.dump(res, open(out / f"{seq}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(walk[:, 0], bins=60, color="#3b6fb6"); ax[0].axvspan(1.2, 1.4, color="orange", alpha=.3, label="보통 걷는 속도 1.2~1.4")
    ax[0].set_xlabel("m/s"); ax[0].set_title("1초 이동 속도"); ax[0].legend()
    ax[1].scatter(walk[::20, 1], walk[::20, 0], s=2, alpha=.3); ax[1].set_xlabel("바닥 깊이 (m, 0 = 먼 곳)"); ax[1].set_ylabel("m/s")
    ax[1].axhspan(1.2, 1.4, color="orange", alpha=.3); ax[1].set_title("깊이별 속도 (원근이 맞으면 평평)")
    plt.rcParams["font.family"] = "Malgun Gothic"
    for a in ax: a.title.set_fontfamily("Malgun Gothic"); a.xaxis.label.set_fontfamily("Malgun Gothic")
    fig.tight_layout(); fig.savefig(out / f"{seq}_speed.png", dpi=110)
    print("저장:", out)


if __name__ == "__main__":
    main()
