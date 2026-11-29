"""
이상행동 감지: 머리 ID 추적(head_track.py) + 바닥 위 속도·방향으로 규칙 4가지 (CPU, 학습 없음) → results/abnormal/

규칙 (실시간처럼 '지난 2초'만 봄, 순간 튀는 값으로 울리지 않게 '몇 초 이상 이어질 때'만):
  ① 뛰기     : 속도 ≥ RUN m/s 가 RUN_SEC초 이어짐                          (보통 걷기 약 1.1~1.4 m/s)
  ② 역주행   : 주변 R m 안 사람들이 한 방향으로 흐르는데(방향 일치 ≥ 0.7, 5명 이상) 그 반대(135° 넘게)로 0.5 m/s 이상 움직임이 CF_SEC초
  ③ 멈춤     : 주변이 0.8 m/s 이상으로 흐르는데 혼자 0.2 m/s 미만으로 STOP_SEC초 (넘어짐·쓰러짐 의심)
  ④ 흩어짐   : 반경 R m 안에서 뛰는 사람(속도 ≥ RUN)이 SCATTER_N명 이상 동시에 (집단 패닉 의심)
속도 = 발 위치(머리 박스 아래 머리 높이 × FOOT)를 바닥 원근 변환으로 m로 바꿔, 지난 2초 위치에 직선을 맞춘 기울기.
평가 (정답 이상행동 데이터가 없어서): 평범한 군중 영상 HT21-03에서 경보 수
  - '정답 추적'으로 돌린 경보 = 규칙 자체가 내는 경보(실제로 뛰거나 멈춘 사람일 수도)
  - '우리 추적'으로 돌린 경보 − 위 = 추적 오류(ID 끊김·박스 흔들림)로 생긴 헛경보
사용법: python src/abnormal.py [eval|render] [영상=HT21-03]
"""
import sys, json, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import head_track as H

FPS, WIN, FOOT = 25, 50, 4.8
RUN, RUN_SEC = 2.5, 1.0
R, CF_SEC, STOP_SEC, SCATTER_N = 3.0, 2.0, 3.0, 4
OUT = ROOT / "results/abnormal"
KINDS = ("뛰기", "역주행", "멈춤", "흩어짐")


class Behavior:
    """프레임마다 [(id, box)]를 넣으면 사람별 속도와 이상행동 상태를 돌려줌"""

    def __init__(self, floor):
        self.floor, self.hist, self.run = floor, {}, {}      # hist: id → {프레임: 바닥 위치}, run: (id, 종류) → 이어진 프레임 수

    def step(self, f, tracks):
        if not tracks:
            return {}, {}
        b = np.array([x for _, x in tracks]); ids = [i for i, _ in tracks]
        feet = self.floor.to_floor(np.stack([(b[:, 0] + b[:, 2]) / 2, b[:, 3] + FOOT * (b[:, 3] - b[:, 1])], 1))
        vel = {}
        for i, p in zip(ids, feet):
            h = self.hist.setdefault(i, {}); h[f] = p
            for k in [k for k in h if k < f - WIN]:
                del h[k]
            fs = sorted(h)
            if len(fs) >= 0.6 * WIN and fs[0] <= f - WIN + 5:      # 지난 2초 중 60% 이상 보였을 때만 속도
                X = np.array(fs, float); Y = np.array([h[k] for k in fs])
                vel[i] = np.linalg.lstsq(np.c_[X, np.ones_like(X)], Y, rcond=None)[0][0] * FPS
        pos = dict(zip(ids, feet)); state = {}
        vids = [i for i in ids if i in vel]
        P = np.array([pos[i] for i in vids]).reshape(-1, 2); V = np.array([vel[i] for i in vids]).reshape(-1, 2)
        sp = np.linalg.norm(V, axis=1) if len(V) else np.zeros(0)
        for k, i in enumerate(vids):
            near = (np.linalg.norm(P - P[k], axis=1) < R); near[k] = False
            cond = {"뛰기": sp[k] >= RUN}
            nv = V[near]
            if len(nv) >= 5:
                mean = nv.mean(0); coh = np.linalg.norm(mean) / (np.linalg.norm(nv, axis=1).mean() + 1e-9)
                ang = np.degrees(np.arccos(np.clip(V[k] @ mean / (sp[k] * np.linalg.norm(mean) + 1e-9), -1, 1)))
                cond["역주행"] = coh >= 0.7 and np.linalg.norm(mean) >= 0.5 and sp[k] >= 0.5 and ang > 135
                cond["멈춤"] = np.linalg.norm(nv, axis=1).mean() >= 0.8 and sp[k] < 0.2
            need = {"뛰기": RUN_SEC, "역주행": CF_SEC, "멈춤": STOP_SEC}
            for kind, c in cond.items():
                key = (i, kind); self.run[key] = self.run.get(key, 0) + 1 if c else 0
                if self.run[key] >= need[kind] * FPS:
                    state.setdefault(i, []).append(kind)
        groups = []                                               # ④ 흩어짐: 반경 R 안에 뛰는 사람 SCATTER_N명 이상
        runners = [k for k in range(len(vids)) if sp[k] >= RUN]
        for k in runners:
            close = [j for j in runners if np.linalg.norm(P[j] - P[k]) < R]
            if len(close) >= SCATTER_N:
                groups.append([vids[j] for j in close])
        for g in groups:
            for i in g:
                if "흩어짐" not in state.get(i, []):
                    state.setdefault(i, []).append("흩어짐")
        return {i: (pos[i], vel.get(i)) for i in ids}, state


def load(name, model="head_general"):
    import json as _j
    from crowd_alarm import Floor
    seq = ROOT / "data/ht21/HT21/train" / name
    cfg = _j.loads((seq / "img1.floor.json").read_text(encoding="utf-8")); floor = Floor(np.array(cfg["floor"], float), cfg["size"])
    dets = list(np.load(ROOT / f"results/pseudo/{model}/{name}.npz", allow_pickle=True)["dets"])
    return seq, floor, dets


def in_roi(floor, box):
    """분석 구역(바닥 설정 사각형) 안의 사람만 판단 (원근 변환은 그 바닥에서만 맞음)"""
    p = floor.to_floor(np.array([[(box[0] + box[2]) / 2, box[3] + FOOT * (box[3] - box[1])]]))[0]
    return 0 <= p[0] <= floor.w and 0 <= p[1] <= floor.d


def run_rules(tracks, floor):
    bh = Behavior(floor); per = []
    for f, tr in enumerate(tracks):
        tr = [(i, b) for i, b in tr if in_roi(floor, b)]
        _, st = bh.step(f, tr); per.append(st)
    return per


def summarize(per):
    """종류별: 경보가 난 사람 수, 경보 프레임 수(사람×프레임)"""
    out = {}
    for kind in KINDS:
        ppl = {i for st in per for i, ks in st.items() if kind in ks}
        out[kind] = {"사람": len(ppl), "사람×초": round(sum(kind in ks for st in per for ks in st.values()) / FPS, 1)}
    return out


def evaluate(name="HT21-03"):
    seq, floor, dets = load(name); n = len(dets); gt = H.load_gt(seq)
    gt_tracks = [gt.get(f + 1, []) for f in range(n)]
    t = H.IDTracker(); mine = [t.update(d) for d in dets]
    res = {"정답 추적": summarize(run_rules(gt_tracks, floor)), "우리 추적(head_general + IDTracker)": summarize(run_rules(mine, floor)),
           "규칙": dict(RUN=RUN, RUN_SEC=RUN_SEC, R=R, CF_SEC=CF_SEC, STOP_SEC=STOP_SEC, SCATTER_N=SCATTER_N, 영상초=n / FPS)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}_eval.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


def render(name="HT21-03", out=None, max_frames=None):
    """우리 추적 + 이상행동 표시 영상 (보통 = 하늘색, 이상 = 빨강/주황 + 글자)"""
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    from cvio import imread
    seq, floor, dets = load(name); n = len(dets) if not max_frames else min(max_frames, len(dets))
    t = H.IDTracker(); bh = Behavior(floor)
    out = out or OUT / f"{name}_abnormal.mp4"; OUT.mkdir(parents=True, exist_ok=True)
    F = "C:/Windows/Fonts/malgunbd.ttf"; f1, f2 = ImageFont.truetype(F, 30), ImageFont.truetype(F, 18)
    col = {"뛰기": (255, 60, 60), "역주행": (255, 150, 0), "멈춤": (255, 220, 0), "흩어짐": (230, 0, 230)}
    vw = None; count = {k: set() for k in KINDS}
    frames = sorted((seq / "img1").glob("*.jpg"))
    poly = np.array(json.loads((seq / "img1.floor.json").read_text(encoding="utf-8"))["floor"], np.int32)
    for f in range(n):
        tr = [(i, b) for i, b in t.update(dets[f]) if in_roi(floor, b)]
        info, st = bh.step(f, tr)
        img = imread(str(frames[f])); cv2.polylines(img, [poly], True, (255, 255, 255), 2)
        for i, b in tr:
            ks = st.get(i, []); c = col[ks[0]][::-1] if ks else (235, 200, 80)
            cv2.rectangle(img, tuple(b[:2].astype(int)), tuple(b[2:].astype(int)), c, 3 if ks else 1)
            for k in ks:
                count[k].add(i)
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); dr = ImageDraw.Draw(pil)
        for i, b in tr:
            ks = st.get(i, [])
            if ks:
                v = info[i][1]; s = np.linalg.norm(v) if v is not None else 0
                dr.text((b[0], b[1] - 22), f"{'·'.join(ks)} {s:.1f}m/s", font=f2, fill=col[ks[0]], stroke_width=2, stroke_fill=(0, 0, 0))
        dr.rectangle((0, 0, 1920, 56), fill=(17, 30, 50))
        dr.text((16, 10), f"{name}  {f / FPS:4.1f}초 · 추적 {len(tr)}명 · 지금 이상: " +
                ("  ".join(f"{k} {sum(k in ks for ks in st.values())}" for k in KINDS)), font=f1, fill=(230, 235, 242))
        frame = cv2.resize(cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR), (1280, 720), interpolation=cv2.INTER_AREA)
        if vw is None:
            vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (1280, 720))
        vw.write(frame)
    vw.release()
    print("영상:", out, {k: len(v) for k, v in count.items()})
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    cmd = a[0] if a else "eval"; name = a[1] if len(a) > 1 else "HT21-03"
    evaluate(name) if cmd == "eval" else render(name)
