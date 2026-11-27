"""여러 군중 영상(약 20개)에서 인원 세기 정확도 재기 + 결과 영상 만들기.

usage: python src/video_bench.py [eval|render|all] [--only 이름]
결과:  results/video_bench/summary.json (영상별 수치), results/video_bench/videos/<영상>.mp4
       → 사용자 확인용으로 '시험 영상/군중영상' 폴더에도 복사

영상 (모두 비상업 연구용 공개 데이터, GitHub에 올리지 않음)
  HT21 (MOTChallenge 머리 추적, CC BY-NC-SA 3.0): train 01~04 = 머리 박스 정답 있음, test 11~15 = 정답 없음
  MOT20 (MOTChallenge 초밀집 보행자, CC BY-NC-SA 3.0): train 01·02·03·05 = 전신 박스 정답, test 04·06·07·08 = 정답 없음
  MOT16 (MOTChallenge 거리 보행자, CC BY-NC-SA 3.0): train 중 사람이 가장 많은 3개, 전신 박스 정답

정확도를 어떻게 재나
  - 정답 인원이 있으면: 프레임마다 |센 인원 − 정답 인원|의 평균(MAE), 센 비율(센 합 ÷ 정답 합), 시간에 따른 인원 흐름 상관.
    머리 박스 정답(HT21)이면 박스 위치까지 맞힌 재현율·정밀도도 (IoU 0.3 이상 1:1, tune_infer.py와 같은 규칙).
  - 정답이 없으면: 밀도 지도 DM-Count 인원과 비교(HT21-03에서 DM-Count는 정답의 106%로 가장 가까웠음) → '참고' 표시.
  - MOT20·MOT16 정답은 전신(가려진 사람 포함, 보행자+서 있는 사람)이라 머리 위치 재현율은 못 잼 → 인원만.
  - 신뢰도 기준은 각 모델을 만든 곳에서 정한 값 그대로(head_base 0.15 = CrowdHuman 검증, n_site_mix 0.17 = HT21-03 검증).
    새 장소에 그냥 설치한 상황을 재는 것이므로 영상마다 다시 맞추지 않는다.
  - n_site_mix는 HT21-01·02·04와 HT21-03 앞 15초로 학습했음 → 그 영상들은 '학습에 씀' 표시.
"""
import argparse, json, pathlib, shutil, sys, time
import numpy as np, cv2, torch
from PIL import Image, ImageDraw, ImageFont
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cvio import imread
import tune_infer as T
from ultralytics import YOLO
import importlib.util
_s = importlib.util.spec_from_file_location("crowd_flow", ROOT / "src/crowd_flow.py"); cf = importlib.util.module_from_spec(_s); _s.loader.exec_module(cf)

OUT = ROOT / "results/video_bench"
SHOW = ROOT.parent.parent / "시험 영상" / "군중영상"
MAX_EVAL = 200          # 영상마다 평가에 쓰는 프레임 수 (고르게 뽑음)
MAX_RENDER = 750        # 결과 영상 길이 (프레임, 25fps면 30초)
MODELS = {"body": ("yolo11n.pt", 0.25, [0]),          # 기존 기능 X (전신), Ultralytics 기본 기준
          "head_base": ("head_base.pt", 0.15, None),  # 우리 머리 모델 (CrowdHuman만)
          "n_site_mix": ("n_site_mix.pt", 0.17, None)}  # 최종 후보 (현장 + HT21 + CrowdHuman 섞어 학습)
SEEN = {"n_site_mix": {"HT21-01", "HT21-02", "HT21-03", "HT21-04"}}
FONT = "C:/Windows/Fonts/malgunbd.ttf"


# ---------------- 영상 목록과 정답 읽기 ----------------
def mot_gt(path, persons):
    g = np.loadtxt(path, delimiter=",", ndmin=2)
    g = g[(g[:, 6] == 1) & np.isin(g[:, 7], persons)]
    out = {}
    for f in np.unique(g[:, 0]).astype(int):
        r = g[g[:, 0] == f][:, 2:6]; out[f] = np.c_[r[:, :2], r[:, :2] + r[:, 2:]]
    return out


def fdst_gt(img):
    j = img.with_suffix(".json")
    if not j.exists():
        return None
    d = json.loads(j.read_text(encoding="utf-8")); boxes = []
    for v in (d.values() if isinstance(d, dict) else []):
        for r in (v.get("regions", []) if isinstance(v, dict) else []):
            a = r.get("shape_attributes", {})
            if "x" in a and "width" in a:
                boxes.append([a["x"], a["y"], a["x"] + a["width"], a["y"] + a["height"]])
    return np.array(boxes, float).reshape(-1, 4)


def sequences():
    seqs = []
    for sp in ("train", "test"):
        for d in sorted((ROOT / "data/ht21/HT21" / sp).glob("HT21-*")):
            gt = mot_gt(d / "gt/gt.txt", [1, 2, 3]) if (d / "gt/gt.txt").exists() else None   # 1 걷는·2 탈것 위·3 서 있는 사람
            seqs.append({"name": d.name, "src": "HT21", "frames": sorted((d / "img1").glob("*.jpg")), "gt": gt, "gt_kind": "head" if gt else None})
    for sp in ("train", "test"):
        for d in sorted((ROOT / "data/mot20/MOT20" / sp).glob("MOT20-*")):
            if d.name in DUP:
                continue
            gt = mot_gt(d / "gt/gt.txt", [1, 7]) if (d / "gt/gt.txt").exists() else None      # 1 보행자·7 서 있는 사람
            seqs.append({"name": d.name, "src": "MOT20", "frames": sorted((d / "img1").glob("*.jpg")), "gt": gt, "gt_kind": "body" if gt else None})
    cand = []                                                                              # MOT16: 정답 있는 train 중 사람이 가장 많은 4개
    for d in sorted((ROOT / "data/mot16/MOT16/train").glob("MOT16-*")):
        gt = mot_gt(d / "gt/gt.txt", [1, 7])
        cand.append((np.mean([len(v) for v in gt.values()]), d, gt))
    for n, d, gt in sorted(cand, key=lambda c: -c[0])[:4]:
        seqs.append({"name": d.name, "src": "MOT16", "frames": sorted((d / "img1").glob("*.jpg")), "gt": gt, "gt_kind": "body"})
    for name in ("MOT16-03", "MOT16-08"):                                                  # 정답 없는 test 중 붐비는 거리 2개
        d = ROOT / "data/mot16/MOT16/test" / name
        seqs.append({"name": name, "src": "MOT16", "frames": sorted((d / "img1").glob("*.jpg")), "gt": None, "gt_kind": None})
    return seqs


# HT21(CroHD)은 MOT20 일부 장면을 머리 박스로 다시 라벨링한 것 → 첫 프레임이 똑같은 영상은 한 번만 씀 (2026-11-26 확인: 화소 차이 0)
DUP = {"MOT20-01": "HT21-01", "MOT20-07": "HT21-11", "MOT20-06": "HT21-15"}


# ---------------- 평가 ----------------
def predict(m, img, conf, cls):
    r = m.predict(img, imgsz=960, conf=conf, classes=cls, max_det=3000, verbose=False)[0]
    return r.boxes.xyxy.cpu().numpy()


def evaluate(seq, models, dm, dev):
    fr = seq["frames"]; idx = np.linspace(0, len(fr) - 1, min(MAX_EVAL, len(fr))).astype(int)
    res = {"name": seq["name"], "src": seq["src"], "frames_total": len(fr), "frames_eval": len(idx), "gt_kind": seq["gt_kind"]}
    img0 = imread(str(fr[0])); res["size"] = [int(img0.shape[1]), int(img0.shape[0])]
    counts = {k: [] for k in list(models) + ["dm", "gt"]}; match = {k: [0, 0, 0] for k in models}    # 맞힘, 예측 수, 정답 수
    for i in idx:
        img = imread(str(fr[i])); g = seq["gt"].get(i + 1, np.zeros((0, 4))) if seq["gt"] else None
        if g is None and seq["gt"]: g = np.zeros((0, 4))
        counts["dm"].append(float(cf.density(dm, img, dev).sum()))
        if seq["gt"]: counts["gt"].append(len(g))
        for k, (m, conf, cls) in models.items():
            b = predict(m, img, conf, cls); counts[k].append(len(b))
            if seq["gt_kind"] == "head" and k != "body":
                match[k][0] += T.match(b, g); match[k][1] += len(b); match[k][2] += len(g)
    ref = np.array(counts["gt"] if seq["gt"] else counts["dm"], float)
    res["ref"] = "정답" if seq["gt"] else "DM-Count"
    res["ref_mean"] = float(ref.mean()); res["ref_max"] = float(ref.max())
    res["models"] = {}
    for k in list(models) + ["dm"]:
        if k == "dm" and not seq["gt"]:
            continue
        c = np.array(counts[k], float)
        r = {"mean": float(c.mean()), "ratio": float(c.sum() / max(ref.sum(), 1)), "MAE": float(np.abs(c - ref).mean()),
             "corr": float(np.corrcoef(c, ref)[0, 1]) if c.std() > 0 and ref.std() > 0 else None,
             "seen": seq["name"] in SEEN.get(k, set())}
        if k in match and match[k][2]:
            r["recall"] = match[k][0] / match[k][2]; r["precision"] = match[k][0] / max(match[k][1], 1)
        res["models"][k] = r
    res["series"] = {k: v for k, v in counts.items() if v}
    return res


# ---------------- 결과 영상 ----------------
def render(seq, m, conf, dm, dev, out):
    fr = seq["frames"][:MAX_RENDER]; fps = 25.0
    ini = fr[0].parent.parent / "seqinfo.ini"
    if ini.exists():
        rate = [l.split("=")[1] for l in ini.read_text().splitlines() if l.startswith("frameRate")]
        fps = float(rate[0]) if rate else fps
    F1, F2 = ImageFont.truetype(FONT, 34), ImageFont.truetype(FONT, 26)
    vw = None; dm_every = max(1, int(fps // 5)); n_dm = 0.0
    from box_track import BoxTracker
    tracker = BoxTracker()          # 깜박임·번쩍 헛박스 줄이기 (평가 evaluate()는 띄엄띄엄 뽑은 프레임이라 추적 안 씀)
    for i, p in enumerate(fr):
        img = imread(str(p)); H, W = img.shape[:2]
        b = tracker.update(predict(m, img, conf, None))
        if i % dm_every == 0:                                   # 밀도 지도는 0.2초마다 (느려서)
            n_dm = float(cf.density(dm, img, dev).sum())
        v = img.copy(); t = max(2, int(round(H / 540)))
        for x1, y1, x2, y2 in b.astype(int):
            cv2.rectangle(v, (x1, y1), (x2, y2), (26, 110, 235), t)
        g = seq["gt"].get(i + 1) if seq["gt"] else None
        hdr = 110
        pil = Image.new("RGB", (W, H + hdr), (17, 30, 50)); pil.paste(Image.fromarray(cv2.cvtColor(v, cv2.COLOR_BGR2RGB)), (0, hdr))
        dr = ImageDraw.Draw(pil); k = W / 1920
        f1, f2 = ImageFont.truetype(FONT, max(16, int(34 * k))), ImageFont.truetype(FONT, max(13, int(26 * k)))
        dr.text((20, 10), f"{seq['name']} ({seq['src']})  {i / fps:5.1f}초 · 머리 YOLO ({MODEL_NAME})", font=f1, fill=(110, 180, 255))
        line = f"머리 탐지 {len(b)}명   ·   밀도 지도 DM-Count {n_dm:.0f}명"
        if g is not None:
            line += f"   ·   정답 {len(g)}명" + (" (전신 기준)" if seq["gt_kind"] == "body" else "")
        dr.text((20, 10 + int(50 * k) + 8), line, font=f2, fill=(230, 235, 242))
        frame = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        ow = 1280; oh = int(frame.shape[0] * ow / frame.shape[1]) // 2 * 2
        frame = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
        if vw is None:
            vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))
        vw.write(frame)
    vw.release()


MODEL_NAME = "n_site_mix"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("what", nargs="?", default="all"); ap.add_argument("--only")
    ap.add_argument("--force", action="store_true", help="이미 만든 영상도 다시 만듦 (추적 넣고 다시 뽑을 때)")
    ap.add_argument("--max-frames", type=int, help="영상마다 앞 N프레임만 (점검용)")
    ap.add_argument("--model", help="render에 쓸 다른 머리 모델 (예: head_general) → videos/<모델>/, 군중영상_<모델>/ 에 따로 저장")
    ap.add_argument("--conf", type=float, help="--model의 신뢰도 기준")
    a = ap.parse_args()
    global MAX_RENDER, MODEL_NAME, SHOW
    if a.max_frames: MAX_RENDER = a.max_frames
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "videos").mkdir(exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seqs = [s for s in sequences() if not a.only or s["name"] == a.only]
    print("영상", len(seqs), "개:", [s["name"] for s in seqs], flush=True)
    dm = cf.load_dm(dev)
    sj = OUT / "summary.json"; summ = json.loads(sj.read_text(encoding="utf-8")) if sj.exists() else {}
    if a.what in ("eval", "all"):
        models = {k: (YOLO(str(ROOT / "models" / w)), c, cls) for k, (w, c, cls) in MODELS.items()}
        for s in seqs:
            if s["name"] in summ and not a.only:
                continue
            t = time.time(); r = evaluate(s, models, dm, dev); summ[s["name"]] = r
            sj.write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
            mm = r["models"]
            print(f"{s['name']:14s} 기준({r['ref']}) 평균 {r['ref_mean']:.0f}명 | " +
                  " | ".join(f"{k} {v['ratio']:.0%} MAE {v['MAE']:.1f}" for k, v in mm.items()) + f"  ({time.time() - t:.0f}초)", flush=True)
    if a.what in ("render", "all"):
        vdir = OUT / "videos"
        if a.model:                                             # 다른 모델은 따로 저장 (기본 n_site_mix 영상은 그대로 둠)
            MODEL_NAME = a.model; SHOW = SHOW.parent / f"군중영상_{a.model}"; vdir = vdir / a.model; vdir.mkdir(exist_ok=True)
        m = YOLO(str(ROOT / "models" / f"{MODEL_NAME}.pt")); conf = a.conf if a.conf else MODELS[MODEL_NAME][1]
        SHOW.mkdir(parents=True, exist_ok=True)
        for s in seqs:
            out = vdir / f"{s['name']}.mp4"
            if out.exists() and not a.only and not a.force:
                continue
            if a.max_frames:                                    # 점검: 결과 폴더·보는 폴더를 건드리지 않음
                out = vdir / f"_check_{s['name']}.mp4"
            t = time.time(); render(s, m, conf, dm, dev, out)
            if a.max_frames:
                out.unlink(missing_ok=True); continue
            shutil.copyfile(out, SHOW / out.name)
            print(f"영상 {out.name} ({time.time() - t:.0f}초)", flush=True)


if __name__ == "__main__":
    main()
