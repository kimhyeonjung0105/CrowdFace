"""
머리 ID 추적 + 바닥 위 속도·방향 (CPU, 학습 없음) → results/head_track/

왜: 이상행동(뛰기·역주행·멈춤·흩어짐)과 군중 흐름을 보려면 '같은 사람'을 프레임마다 이어야 한다.
    머리는 위에서 찍은 CCTV에서 가장 덜 가려지는 부위라 전신보다 추적이 오래 이어진다.
추적기 (IDTracker, 직접 구현 — ByteTrack의 2단계 짝짓기 아이디어):
  1. 트랙마다 지난 움직임으로 이번 위치를 예측 (등속 가정)
  2. 신뢰도 HI 이상 박스와 먼저 짝 (IoU 0.3 이상, 큰 IoU부터 1:1)
  3. 짝 못 찾은 트랙은 신뢰도 LO~HI '기준 바로 아래' 박스와 한 번 더 짝
     → check_flicker.py: 놓친 프레임의 76%가 기준 바로 아래였음. 새 사람은 HI 이상으로만 시작하므로 헛박스는 안 늘어남
  4. 3프레임 이상 잡혀야 확정(번쩍 헛박스 제거), MAX_MISS 프레임까지 못 찾으면 예측 위치로 기다렸다가 다시 이어 줌(가려졌다 나오는 머리)
비교: 같은 탐지 결과를 Ultralytics ByteTrack(기존 구현)에 넣은 결과
평가 (HT21-03, 정답 추적 ID 있음, 학습에 안 쓴 영상):
  - MOTA = 1 − (놓침 + 헛박스 + ID 바뀜) ÷ 정답 수,  IDF1 = 정답 사람과 추적 ID를 1:1로 묶었을 때 맞게 이어진 비율
  - 속도: 발 위치(머리 박스 아래 머리 높이 × FOOT)를 바닥 원근 변환(homography.py, img1.floor.json 10m×30m)으로 m 단위로 바꾸고 1초 간격으로 잼
          → 정답 박스로 잰 같은 사람의 속도와 비교
사용법: python src/head_track.py [영상 이름=HT21-03] [모델=head_general]
"""
import sys, json, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from box_track import iou_mat

HI, LO, IOU, AGE_MIN, MAX_MISS = 0.14, 0.05, 0.3, 3, 10     # HI = head_general 인원 세기 기준(CrowdHuman 검증)
FOOT, FPS = 4.8, 25
OUT = ROOT / "results/head_track"


def greedy(m, thr):
    """IoU 행렬 → (행, 열) 짝 목록, 큰 값부터 1:1"""
    r, c = np.nonzero(m >= thr); used_r, used_c, out = set(), set(), []
    for k in np.argsort(-m[r, c]):
        if r[k] in used_r or c[k] in used_c:
            continue
        used_r.add(r[k]); used_c.add(c[k]); out.append((r[k], c[k]))
    return out


class IDTracker:
    def __init__(self, hi=HI, lo=LO, iou=IOU, age_min=AGE_MIN, max_miss=MAX_MISS):
        self.hi, self.lo, self.iou, self.age_min, self.max_miss = hi, lo, iou, age_min, max_miss
        self.tracks, self.next_id = [], 1      # 트랙: dict(id, box, vel, hits, miss)

    def update(self, dets):
        """dets [N,5] (x1,y1,x2,y2,conf) → 이번 프레임에 보이는 확정 트랙 [(id, box)]"""
        dets = np.asarray(dets, float).reshape(-1, 5)
        for t in self.tracks:                                    # 1. 등속 예측: 마지막으로 '잡힌' 박스 + 속도 × 지난 프레임 수
            t["pred"] = t["last"] + t["vel"] * (t["miss"] + 1)   #    (예측 위치에 예측을 또 쌓으면 놓친 동안 박스가 밀려나 다시 못 이음 — 고친 버그)
        hi_i = np.nonzero(dets[:, 4] >= self.hi)[0]; lo_i = np.nonzero((dets[:, 4] >= self.lo) & (dets[:, 4] < self.hi))[0]
        free_t = list(range(len(self.tracks))); used_d = set()
        # 2·3. 놓친 지 오래되지 않은 트랙부터, 높은 박스 먼저 → 남은 트랙은 낮은 박스로
        for idx in (hi_i, lo_i):
            if not len(idx) or not free_t:
                continue
            m = iou_mat(np.array([self.tracks[k]["pred"] for k in free_t]), dets[idx, :4])
            m -= 1e-3 * np.array([self.tracks[k]["miss"] for k in free_t])[:, None]   # IoU가 같으면 방금까지 보이던 트랙 우선
            pairs = greedy(m, self.iou); taken = set()
            for a, b in pairs:
                t = self.tracks[free_t[a]]; nb = dets[idx[b], :4]
                v = (nb - t["last"]) / (t["miss"] + 1)
                t["vel"] = 0.7 * t["vel"] + 0.3 * v if t["hits"] > 1 else v * 0.5   # 움직임은 부드럽게 (박스 흔들림이 속도로 번지지 않게)
                t["last"], t["hits"], t["miss"] = nb, t["hits"] + 1, 0
                taken.add(a); used_d.add(idx[b])
            free_t = [k for j, k in enumerate(free_t) if j not in taken]
        for k in free_t:                                         # 못 찾은 트랙: 예측 위치에서 기다림
            self.tracks[k]["miss"] += 1
        self.tracks = [t for t in self.tracks if t["miss"] <= self.max_miss]
        # 새 사람은 높은 박스로만 시작. 단, 기다리는 트랙의 예측 위치와 많이 겹치면(IoU ≥ 0.2) 같은 사람이 다시 나온 것 → 그 트랙에 붙임
        new = [i for i in hi_i if i not in used_d]
        wait = [t for t in self.tracks if t["miss"] > 0]
        if new and wait:
            m = iou_mat(dets[new, :4], np.array([t["last"] + t["vel"] * t["miss"] for t in wait]))
            for a, b in greedy(m, 0.2):
                t = wait[b]; t["last"], t["hits"], t["miss"] = dets[new[a], :4], t["hits"] + 1, 0; used_d.add(new[a])
        for i in hi_i:
            if i not in used_d:
                self.tracks.append(dict(id=self.next_id, last=dets[i, :4], vel=np.zeros(4), hits=1, miss=0)); self.next_id += 1
        return [(t["id"], t["last"].copy()) for t in self.tracks if t["hits"] >= self.age_min and t["miss"] == 0]


def bytetrack_run(dets, frame_size):
    """같은 탐지 결과를 Ultralytics ByteTrack(기존 구현)에 넣음"""
    from types import SimpleNamespace
    from ultralytics.trackers.byte_tracker import BYTETracker
    cfg = SimpleNamespace(track_high_thresh=HI, track_low_thresh=LO, new_track_thresh=HI, track_buffer=30, match_thresh=0.8, fuse_score=True)
    bt = BYTETracker(cfg); out = []

    class R:                                                     # BYTETracker가 읽는 최소한의 결과 모양
        def __init__(s, d):
            s.conf = d[:, 4]; s.cls = np.zeros(len(d)); s.xyxy = d[:, :4]
            s.xywh = np.c_[(d[:, 0] + d[:, 2]) / 2, (d[:, 1] + d[:, 3]) / 2, d[:, 2] - d[:, 0], d[:, 3] - d[:, 1]]
        def __len__(s): return len(s.conf)
        def __getitem__(s, k):
            return R(np.c_[s.xyxy[k], s.conf[k]].reshape(-1, 5))
    for d in dets:
        d = np.asarray(d, float).reshape(-1, 5); d = d[d[:, 4] >= LO]
        tr = bt.update(R(d), np.zeros((frame_size[0], frame_size[1], 3), np.uint8))
        out.append([(int(x[4]), x[:4].astype(float)) for x in tr])
    return out


def load_gt(seq):
    g = np.loadtxt(seq / "gt/gt.txt", delimiter=","); g = g[g[:, 6] == 1]
    return {int(f): [(int(r[1]), np.r_[r[2:4], r[2:4] + r[4:6]]) for r in g[g[:, 0] == f]] for f in np.unique(g[:, 0])}


def mot_eval(pred, gt, n):
    """pred·gt: 프레임마다 [(id, box)] → MOTA, IDF1, ID 바뀜, 재현율·정밀도"""
    from scipy.optimize import linear_sum_assignment
    fn = fp = idsw = ngt = npred = tp = 0; last = {}; pairs_cnt = {}
    gt_ids, pr_ids = set(), set()
    for f in range(n):
        g = gt.get(f + 1, []); p = pred[f]; ngt += len(g); npred += len(p)
        gt_ids |= {i for i, _ in g}; pr_ids |= {i for i, _ in p}
        pairs = []
        if g and p:
            m = iou_mat(np.array([b for _, b in g]), np.array([b for _, b in p]))
            # CLEAR MOT 방식: 지난 프레임의 짝(정답 id ↔ 추적 id)이 아직 IoU 0.3 이상이면 먼저 그대로 유지
            # (안 그러면 추적은 멀쩡한데 평가가 옆 사람 박스와 짝을 바꿔 'ID 바뀜'으로 잘못 셈)
            pid = {pi: k for k, (pi, _) in enumerate(p)}; ua, ub = set(), set()
            for a, (gi, _) in enumerate(g):
                b = pid.get(last.get(gi))
                if b is not None and b not in ub and m[a, b] >= 0.3:
                    pairs.append((a, b)); ua.add(a); ub.add(b)
            m2 = m.copy(); m2[list(ua), :] = 0; m2[:, list(ub)] = 0
            pairs += greedy(m2, 0.3)
        tp += len(pairs); fn += len(g) - len(pairs); fp += len(p) - len(pairs)
        for a, b in pairs:
            gi, pi = g[a][0], p[b][0]
            if gi in last and last[gi] != pi:
                idsw += 1
            last[gi] = pi; pairs_cnt[(gi, pi)] = pairs_cnt.get((gi, pi), 0) + 1
    gl, pl = sorted(gt_ids), sorted(pr_ids); gix = {g: i for i, g in enumerate(gl)}; pix = {p: i for i, p in enumerate(pl)}
    M = np.zeros((len(gl), len(pl)))
    for (gi, pi), c in pairs_cnt.items():
        M[gix[gi], pix[pi]] = c
    r, c = linear_sum_assignment(-M); idtp = M[r, c].sum()
    return {"MOTA": round(1 - (fn + fp + idsw) / ngt, 4), "IDF1": round(2 * idtp / (ngt + npred), 4), "ID 바뀜": int(idsw),
            "ID 바뀜/정답 사람": round(idsw / len(gl), 2), "재현율": round(tp / ngt, 4), "정밀도": round(tp / max(npred, 1), 4),
            "정답 사람 수": len(gl), "추적 ID 수": len(pl)}


def speeds(tracks_per_frame, floor, n, win=2 * FPS):
    """ID마다 바닥 위 발 위치(m) → win 프레임(2초) 동안 위치에 직선을 맞춘 기울기 = 속도(m/s). {id: [(프레임, vx, vy)]}
    왜 2초 직선: HT21-03에서 정답 속도와 비교한 같은 사람 속도 차이(중앙값 / 90%) —
      1초 양 끝점 0.44 / 1.42 m/s, 1초 직선 0.40 / 1.36, 2초 끝점 0.27 / 0.88, **2초 직선 0.24 / 0.82** (박스 흔들림이 평균돼 줄어듦)"""
    pos = {}
    for f in range(n):
        for i, b in tracks_per_frame[f]:
            foot = np.array([[(b[0] + b[2]) / 2, b[3] + FOOT * (b[3] - b[1])]])
            pos.setdefault(i, {})[f] = floor.to_floor(foot)[0]
    out = {}
    for i, d in pos.items():
        for f, p in d.items():
            if f + win not in d:
                continue
            fs = [k for k in range(f, f + win + 1) if k in d]
            if len(fs) < 0.6 * win:                               # 중간에 너무 많이 놓친 구간은 안 잼
                continue
            X = np.array(fs, float); Y = np.array([d[k] for k in fs])
            v = np.linalg.lstsq(np.c_[X, np.ones_like(X)], Y, rcond=None)[0][0] * FPS
            out.setdefault(i, []).append((f, v[0], v[1]))
    return out


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "HT21-03"; model = sys.argv[2] if len(sys.argv) > 2 else "head_general"
    seq = ROOT / "data/ht21/HT21/train" / name
    dets = list(np.load(ROOT / f"results/pseudo/{model}/{name}.npz", allow_pickle=True)["dets"])   # pseudo_label.py가 만든 탐지(신뢰도 0.05 이상)
    n = len(dets); gt = load_gt(seq)
    from crowd_alarm import Floor
    cfg = json.loads((seq / "img1.floor.json").read_text(encoding="utf-8")); floor = Floor(np.array(cfg["floor"], float), cfg["size"])
    res = {}
    plain = [[(k, d[k, :4]) for k in np.nonzero(d[:, 4] >= HI)[0]] for d in dets]          # 추적 없이 (ID 없음 → 프레임마다 새 번호)
    uid = 0; noid = []
    for p in plain:
        noid.append([(uid + k, b) for k, (_, b) in enumerate(p)]); uid += len(p)
    res["추적 없음 (기준 0.14)"] = mot_eval(noid, gt, n)
    trk = IDTracker(); mine = [trk.update(d) for d in dets]
    res["직접 구현 IDTracker"] = mot_eval(mine, gt, n)
    try:
        res["Ultralytics ByteTrack"] = mot_eval(bytetrack_run(dets, (1080, 1920)), gt, n)
    except Exception as e:
        res["Ultralytics ByteTrack"] = f"실패: {e}"
    # 속도: 같은 사람(정답 ID와 가장 많이 겹친 추적 ID)의 1초 평균 속도 비교
    gts = speeds([gt.get(f + 1, []) for f in range(n)], floor, n); prs = speeds(mine, floor, n)
    gt_sp = np.array([np.hypot(vx, vy) for v in gts.values() for _, vx, vy in v])
    pr_sp = np.array([np.hypot(vx, vy) for v in prs.values() for _, vx, vy in v])
    # 짝: 프레임마다 정답-추적 박스 짝 → (정답 id, 추적 id, 프레임)에서 둘 다 속도가 있으면 비교
    gsp = {(i, f): (vx, vy) for i, v in gts.items() for f, vx, vy in v}; psp = {(i, f): (vx, vy) for i, v in prs.items() for f, vx, vy in v}
    diff, ang = [], []
    for f in range(n):
        g = gt.get(f + 1, []); p = mine[f]
        if not g or not p:
            continue
        for a, b in greedy(iou_mat(np.array([x for _, x in g]), np.array([x for _, x in p])), 0.3):
            k1, k2 = (g[a][0], f), (p[b][0], f)
            if k1 in gsp and k2 in psp:
                v1, v2 = np.array(gsp[k1]), np.array(psp[k2]); diff.append(np.linalg.norm(v1 - v2))
                if np.linalg.norm(v1) > 0.3:
                    ang.append(np.degrees(np.arccos(np.clip(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9), -1, 1))))
    res["속도"] = {"정답 박스 속도 중앙값 m/s": round(float(np.median(gt_sp)), 2), "추적 속도 중앙값 m/s": round(float(np.median(pr_sp)), 2),
                 "같은 사람 속도 차이 중앙값 m/s": round(float(np.median(diff)), 3), "속도 차이 90% m/s": round(float(np.percentile(diff, 90)), 3),
                 "방향 차이 중앙값 °(0.3m/s 이상 걷는 사람)": round(float(np.median(ang)), 1), "비교한 (사람, 시점) 수": len(diff)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}_{model}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
