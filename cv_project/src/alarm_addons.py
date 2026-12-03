"""
crowd_alarm.py에 붙이는 추가 기능 두 가지 (2026-11-29 통합)

1. DMSwitch — 빽빽한 칸은 밀도 지도(DM-Count)로 세기
   왜: 머리 탐지는 머리가 겹칠 만큼 빽빽하면 무너진다(JHU: 빽빽함 c<1에서 재현율 45%, HT21-03 카메라에서 c≈1 ↔ ㎡당 약 3.9명).
       경보 단계(주의 3·위험 5명/㎡)가 바로 그 구간이라, 그 칸은 밀도 지도가 대신 센다 (switch_count.py: 화면 단위 전환으로 오차 절반).
   방법: DM-Count 밀도 지도(화소마다 사람 수)를 '그 화소가 머리라면 발은 어디인가'(머리 크기 직선 × 발 배수)로 바닥 칸에 모음
         → 칸의 머리 탐지 밀도가 SWITCH 명/㎡ 이상이면 그 칸 값 = max(탐지, 밀도 지도)
         (max: 밀도 지도는 한산한 곳을 부풀리지만 빽빽한 곳은 덜 놓침. 탐지가 더 크면 그대로 둠)
2. AnomalyWatch — 평소 대비 이상행동 (relative_alarm.py·eval_umn.py와 같은 규칙)
   왜: 절대 기준은 장면마다 안 맞았다(군중 압력은 평범한 교차로가 논문 기준의 17배, UMN 뛰기 기준 AUC 0.51).
       처음 BASE초를 '이 카메라의 평소'로 삼아 z점수로 보면 UMN 패닉 AUC 0.975, 평범한 HT21-03 헛경보 0초.
   - 머리 ID 추적(head_track.IDTracker) → 사람별 지난 2초 속도(abnormal.Behavior, 바닥 원근 변환 m/s)
   - 장면 경보: max(평균 속도 z, 3초 안 사람 수 감소 z(표준편차 하한 0.1)) ≥ 8.5 가 0.5초
   - 사람 '뛰기': 평소 사람 속도 중앙값 + 6·MAD 이상이 1초 → 빨간 박스
   한계: 패닉 정답은 연출 영상(UMN)뿐이라 실제 압사 상황은 검증 못 함 → 화면에 '보조 경보'로 표시
"""
import numpy as np, cv2
import head_track as H
import abnormal as A
from hybrid_count import head_size_line

STEP_PX, DM_EVERY_SEC = 8, 0.2
BASE, Z_ALARM, K_MAD = 10.0, 8.5, 6.0


class DMSwitch:
    def __init__(self, floor, foot, switch, device):
        import crowd_flow as cf
        self.cf, self.floor, self.foot, self.switch, self.dev = cf, floor, foot, switch, device or ("cuda" if __import__("torch").cuda.is_available() else "cpu")
        self.dm = cf.load_dm(self.dev); self.grid = None; self.cell_dm = None; self.n_used = 0
        self.index = {(i, j): k for k, (i, j, _, _) in enumerate(floor.cells)}
        self.area = np.array([a for _, _, a, _ in floor.cells])

    def _grid(self, shape, boxes):
        """화소 묶음(8px)마다 → 바닥 칸 번호 (그 자리 머리 크기로 발 위치를 내려서)"""
        size = head_size_line(boxes) if len(boxes) >= 5 else None
        if size is None:
            return None
        Hh, W = shape[:2]; ys, xs = np.mgrid[STEP_PX // 2:Hh:STEP_PX, STEP_PX // 2:W:STEP_PX]
        px = np.c_[xs.ravel(), ys.ravel()].astype(float)
        fm = self.floor.to_floor(px + np.c_[np.zeros(len(px)), self.foot * size(px[:, 1])])
        cid = np.full(len(px), -1)
        ok = (fm[:, 0] >= 0) & (fm[:, 0] < self.floor.w) & (fm[:, 1] >= 0) & (fm[:, 1] < self.floor.d)
        for n in np.nonzero(ok)[0]:
            cid[n] = self.index.get((int(fm[n, 0] // 2.0), int(fm[n, 1] // 2.0)), -1)
        return px.astype(int), cid

    def update(self, frame, boxes, i, fps):
        """DM_EVERY_SEC마다 밀도 지도를 새로 계산해 칸별 ㎡당 인원을 저장"""
        if self.grid is None:
            self.grid = self._grid(frame.shape, boxes)
            if self.grid is None:
                return
        if self.cell_dm is None or i % max(1, int(DM_EVERY_SEC * fps)) == 0:
            den = self.cf.density(self.dm, frame, self.dev)
            px, cid = self.grid; d = den[px[:, 1], px[:, 0]] * STEP_PX * STEP_PX; ok = cid >= 0
            self.cell_dm = np.bincount(cid[ok], d[ok], len(self.area)) / self.area

    def apply(self, dens):
        """탐지 밀도(1초 평균) → 빽빽한 칸만 max(탐지, 밀도 지도)"""
        dens = np.asarray(dens, float)
        if self.cell_dm is None:
            self.n_used = 0; return dens
        use = dens >= self.switch; self.n_used = int(use.sum())
        out = dens.copy(); out[use] = np.maximum(dens[use], self.cell_dm[use])
        return out


class AnomalyWatch:
    def __init__(self, floor, foot, fps, hi):
        A.FOOT, A.FPS, A.WIN = foot, fps, int(2 * fps)
        self.fps, self.floor = fps, floor
        self.trk = H.IDTracker(hi=hi); self.bh = A.Behavior(floor)
        self.speeds, self.cnts, self.base_sp = [], [], []
        self.run = {}; self.alarm_k = 0; self.state = {"단계": "평소 학습 중", "z속도": 0.0, "z흩어짐": 0.0, "뛰는 사람": 0, "경보": None}
        self.runners = []; self.base = None

    def update(self, f, dets):
        """dets [N,5] (신뢰도 0.05 이상) → 이 프레임 상태"""
        tr = [(i, b) for i, b in self.trk.update(dets) if A.in_roi(self.floor, b)]
        info, _ = self.bh.step(f, tr)
        sp = {i: np.linalg.norm(v) for i, (p, v) in info.items() if v is not None}
        self.speeds.append(np.mean(list(sp.values())) if sp else np.nan); self.cnts.append(len(tr))
        n0 = int(BASE * self.fps)
        if f < n0:
            self.base_sp += list(sp.values())
            self.state["단계"] = f"평소 학습 중 ({BASE - f / self.fps:.0f}초 남음)"; return self.state
        if self.base is None:                                          # 처음 BASE초로 '평소' 정하기
            s = self._smooth(np.array(self.speeds[:n0])); d = self._drop(n0)
            bs = np.array(self.base_sp) if self.base_sp else np.array([1.2])
            med = np.median(bs); mad = np.median(np.abs(bs - med)) * 1.4826
            self.base = dict(sp=(np.nanmean(s), np.nanstd(s) + 1e-6), dr=(d.mean(), max(d.std(), 0.1)), run=med + K_MAD * mad)
        h = max(1, int(self.fps / 2))                                  # 지난 0.5초 평균 (relative_alarm.py와 같음)
        s = np.nanmean(self.speeds[-h:]) if np.any(~np.isnan(self.speeds[-h:])) else self.base["sp"][0]
        d = self._drop(len(self.cnts))[-h:].mean()
        zs = (s - self.base["sp"][0]) / self.base["sp"][1]; zd = (d - self.base["dr"][0]) / self.base["dr"][1]
        z = np.nanmax([zs, zd]); self.alarm_k = self.alarm_k + 1 if z >= Z_ALARM else 0
        self.runners = []
        for i, v in sp.items():
            self.run[i] = self.run.get(i, 0) + 1 if v >= self.base["run"] else 0
            if self.run[i] >= self.fps:
                self.runners.append(i)
        boxes = dict(tr)
        self.state = {"단계": "감시 중", "z속도": float(np.nan_to_num(zs)), "z흩어짐": float(np.nan_to_num(zd)),
                      "뛰는 사람": len(self.runners), "뛰기 기준": float(self.base["run"]),
                      "경보": ("흩어짐" if zd >= zs else "집단 빠른 움직임") if self.alarm_k >= int(0.5 * self.fps) else None,
                      "뛰는 박스": [boxes[i] for i in self.runners if i in boxes]}
        return self.state

    def _smooth(self, x):
        """빈 값(속도를 잴 사람이 없던 프레임)은 직전 값으로 채우고 0.5초 평균"""
        x = x.copy()
        for k in range(1, len(x)):
            if np.isnan(x[k]): x[k] = x[k - 1]
        x = np.nan_to_num(x); k = max(1, int(self.fps / 2))
        return np.convolve(x, np.ones(k) / k, "same") if len(x) >= k else x

    def _drop(self, n):
        """프레임마다 '지난 3초 최대 인원 대비 줄어든 비율'. 평소 구간을 정할 땐 처음부터, 그 뒤엔 최근 1초만 계산(빠르게)"""
        c = np.array(self.cnts[:n], float); W = int(3 * self.fps)
        start = max(0, n - int(self.fps)) if self.base is not None else 0
        return np.array([1 - c[i] / max(c[max(0, i - W):i + 1].max(), 1) for i in range(start, n)])
