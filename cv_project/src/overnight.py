"""자는 동안 돌리는 머리 모델 실험 묶음 — 순서대로 학습하고 같은 방식으로 평가해 표 한 장으로 정리.

사용법: python src/overnight.py            (전부, 끝난 실험은 건너뜀 → 끊겨도 다시 실행하면 이어서)
        python src/overnight.py --list     (실험 목록과 예상 시간만 보기)
        python src/overnight.py --only E3  (하나만)
        python src/overnight.py --shutdown (다 끝나면 5분 뒤 PC 종료)
        python src/overnight.py --check    (★ 본 실행 전 점검: 남은 실험마다 1 epoch·학습 사진 2%로 끝까지 돌려 봄, 10~20분)
결과: results/overnight/summary.md (표), summary.json, log.txt / 모델은 models/<이름>.pt

왜 이렇게 짰나
- 질문: 시연 영상(HT21-03)에서 머리 재현율 약 70%(정밀도 90% 기준)를 넘으려면 무엇이 효과적인가?
  · 데이터 양: 현장 프레임을 더 많이 (E1)
  · 학습 길이: 같은 데이터로 더 오래 (E2)
  · 입력 크기: 1280으로 학습·예측 (E3, E4)
  · 모델 크기: YOLO11n → YOLO11s (E5 → E6 → E7)  ← 가장 오래 걸려 마지막
- 짧은 실험부터 돌려, 밤중에 멈춰도 앞 결과는 남게 함. 실험 하나가 실패해도 다음으로 넘어감.
- 평가는 모두 같은 규칙 (evaluate):
  · 현장 평가: 기준은 HT21-03 16~24초에서 정하고 25~40초에서 시험 (현장 적응 모델도 학습에 안 쓴 구간)
      - 센 합 = 정답 합 기준: 재현율·정밀도·헛박스/프레임·MAE
      - 정밀도 90% 기준: 그때의 재현율 (헛박스를 같게 맞춘 공정 비교)
  · 처음 보는 장소 평가: 기준은 HT21-02 뒤 20%, HT21-03 전체에서 시험 (HT21-03을 학습에 쓴 모델은 '해당 없음')
- Windows 절전 방지: 돌아가는 동안 SetThreadExecutionState로 잠들지 않게 함 (끝나면 원래대로).
"""
import argparse, contextlib, ctypes, json, os, pathlib, shutil, sys, time, traceback
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import convert_ht21 as C
import tune_infer as T
from ultralytics import YOLO

MODELS, RUNS, OUT = ROOT / "models", ROOT / "runs/head", ROOT / "results/overnight"
FPS = 25
VAL03 = list(range(16 * FPS + 1, 24 * FPS + 1))[::5]       # 16~24초
TEST03 = list(range(25 * FPS + 1, 1001))[::5]              # 25~40초
N02 = 3315; CUT02 = int(N02 * 0.8)
VAL02 = list(range(CUT02 + 1, N02 + 1, 10))                # HT21-02 뒤 20%
ALL03 = list(range(1, 1001, 10))


def log(msg):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(OUT / "log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------- 데이터 ----------
def site_data(step):
    """HT21-03 0~15초를 step 프레임마다 + 기존 HT21 학습 데이터 → data/site03_s<step>/"""
    out = ROOT / f"data/site03_s{step}"
    yaml = out / "site03.yaml"
    if yaml.exists():
        return yaml
    for d in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / d).mkdir(parents=True, exist_ok=True)
    C.OUT = out
    n, h = C.convert("HT21-03", list(range(1, 15 * FPS + 1))[::step], "train")
    C.convert("HT21-03", VAL03, "val")
    old = ROOT / "data/ht21_yolo"
    for img in (old / "images/train").glob("*.jpg"):
        dst = out / "images/train" / img.name
        if not dst.exists():
            try: os.link(img, dst)
            except OSError: shutil.copyfile(img, dst)
        shutil.copyfile(old / "labels/train" / (img.stem + ".txt"), out / "labels/train" / (img.stem + ".txt"))
    yaml.write_text(f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: head\n", encoding="utf-8")
    log(f"  데이터 {out.name}: HT21-03 학습 {n}장(머리 {h:,}개) + 기존 HT21")
    return yaml


CH = ROOT / "data/head_yolo/head.yaml"
HT = ROOT / "data/ht21_yolo/ht21.yaml"


def link(src, dst):
    if not dst.exists():
        try: os.link(src, dst)
        except OSError: shutil.copyfile(src, dst)


def site_mix_data(n_ch=2000, n_ch_val=300):
    """잊지 않게: 현장 375장 + 기존 HT21 + CrowdHuman 2,000장 → data/site03_mix/
    검증도 현장 16~24초 + CrowdHuman 300장을 같이 둬서 best.pt가 한쪽만 잘하는 모델로 뽑히지 않게 함."""
    out = ROOT / "data/site03_mix"; yaml = out / "mix.yaml"
    if yaml.exists():
        return yaml
    base = pathlib.Path(str(site_data(1))).parent
    for sub in ("train", "val"):
        (out / "images" / sub).mkdir(parents=True, exist_ok=True); (out / "labels" / sub).mkdir(parents=True, exist_ok=True)
        for img in (base / "images" / sub).glob("*.jpg"):
            link(img, out / "images" / sub / img.name)
            shutil.copyfile(base / "labels" / sub / (img.stem + ".txt"), out / "labels" / sub / (img.stem + ".txt"))
    ch = ROOT / "data/head_yolo"
    rng = np.random.default_rng(0)
    for sub, n in (("train", n_ch), ("val", n_ch_val)):
        ims = sorted((ch / "images" / sub).glob("*.jpg")); ims = [ims[i] for i in rng.choice(len(ims), n, replace=False)]
        for img in ims:
            link(img, out / "images" / sub / f"ch_{img.name}")
            lab = ch / "labels" / sub / (img.stem + ".txt")
            (out / "labels" / sub / f"ch_{img.stem}.txt").write_text(lab.read_text() if lab.exists() else "")
    yaml.write_text(f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: head\n", encoding="utf-8")
    log(f"  데이터 site03_mix: 현장 375장 + HT21 + CrowdHuman {n_ch}장 (검증 + CrowdHuman {n_ch_val}장)")
    return yaml


def other_data(r, models, cbins=False):
    """다른 데이터에서도 되나 (eval_unseen.py): CrowdHuman 검증 + JHU. r에 결과를 붙여 돌려줌"""
    import eval_unseen as U
    lim = 6 if CHECK else None
    models = {(str(weights(k)) if CHECK else k): v for k, v in models.items()}
    r["other_ch"] = U.eval_ch(models, limit=lim)
    r["other_jhu"] = U.eval_jhu(models, limit=lim, maxn=500)
    if cbins:                                                    # 빽빽한 사진까지 (겹친 머리에서 무너지는지)
        r["other_jhu_dense"] = U.eval_jhu(models, limit=lim, maxn=3000, cbins=True)
    for k, v in r["other_ch"].items():
        log(f"  다른 데이터 {k}: CrowdHuman 재현율 {v['used']['recall']:.1%} MAE {v['used']['MAE']:.1f} | "
            f"JHU 재현율 {r['other_jhu'][k]['used']['recall']:.1%} MAE {r['other_jhu'][k]['used']['MAE']:.1f}")
    return r


def videos():
    """GPU 대기 목록 5: 영상 다시 뽑기 (점검 땐 앞 1초만)"""
    import subprocess
    py = sys.executable; frames = str(ROOT / "data/ht21/HT21/train/HT21-03/img1")
    jobs = [[py, str(ROOT / "src/crowd_alarm.py"), frames, str(ROOT / "results/demo_ht21_03_nsite.mp4"),
             "--model", "n_site_all", "--conf", "0.17", "--levels", "1,1.33,1.67"],
            [py, str(ROOT / "src/switch_video.py"), frames, str(ROOT / "results/switch_ht21_03.mp4")]]
    if CHECK:
        RUNS_CHECK.mkdir(parents=True, exist_ok=True)
        jobs[0][3] = str(RUNS_CHECK / "demo_check.mp4"); jobs[0] += ["--max-sec", "1", "--foot", "5.47"]
        jobs[1][3] = str(RUNS_CHECK / "switch_check.mp4"); jobs[1] += ["--max-frames", "25"]
    for j in jobs:
        p = subprocess.run(j, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if p.returncode:
            raise RuntimeError(f"{pathlib.Path(j[1]).name} 실패: {(p.stderr or p.stdout)[-400:]}")
        log(f"  영상 완료: {j[3]}")
    return None


TEST_DIR = ROOT.parent.parent / "시험 영상"        # 사용자가 영상을 보는 폴더 (컴퓨터비전_미니프로젝트/시험 영상)


def floor_redo():
    """GPU 대기 목록 4: 새 바닥 설정(10m×30m 보정, measure_floor.py)으로 밀도·경보 평가와 시연 영상을 다시 냄"""
    import subprocess
    py = sys.executable; seq = ROOT / "data/ht21/HT21/train/HT21-03"; frames = str(seq / "img1")
    out = RUNS_CHECK if CHECK else ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [("eval_video", [py, str(ROOT / "src/eval_video.py"), str(seq), "--out", str(out / "eval_video")] + (["--step", "50"] if CHECK else [])),
            ("eval_floor_hybrid", [py, str(ROOT / "src/eval_floor_hybrid.py")] + (["6"] if CHECK else []))]
    for m in ("n_site_mix", "n_site_all"):                                # 최종 후보 + 지난번 시연 모델
        v = out / ("demo_ht21_03_mix.mp4" if m == "n_site_mix" else "demo_ht21_03_nsite.mp4")
        jobs.append((v.name, [py, str(ROOT / "src/crowd_alarm.py"), frames, str(v), "--model", m, "--conf", "0.17", "--levels", "1,1.33,1.67"]
                     + (["--max-sec", "1", "--foot", "5.4"] if CHECK else [])))
    for name, j in jobs:
        p = subprocess.run(j, capture_output=True, text=True, encoding="utf-8", errors="replace")
        (out / f"{name}_log.txt").write_text(p.stdout + "\n" + p.stderr, encoding="utf-8")
        if p.returncode:
            raise RuntimeError(f"{name} 실패: {(p.stderr or p.stdout)[-400:]}")
        keep = [l for l in p.stdout.splitlines() if "흐름 일치" in l or "경보" in l] if name.startswith("eval") else []
        log(f"  {name} 완료" + ((": " + " | ".join(keep))[:800] if keep else ""))
    if not CHECK:                                                         # 사용자가 보는 폴더에도 넣음
        TEST_DIR.mkdir(exist_ok=True)
        shutil.copyfile(out / "demo_ht21_03_mix.mp4", TEST_DIR / "HT21-03_경보시연_n_site_mix.mp4")
        shutil.copyfile(out / "demo_ht21_03_nsite.mp4", TEST_DIR / "HT21-03_경보시연_n_site_all.mp4")
        log(f"  영상 복사: {TEST_DIR}")
    return {"floor_redo": "완료"}


def retrack_videos():
    """GPU 대기 목록 2 (2026-11-27): 간단 추적(box_track.py) 넣고 경보 영상 2개 + 군중 영상 20개 다시 만들기"""
    import subprocess
    py = sys.executable; frames = str(ROOT / "data/ht21/HT21/train/HT21-03/img1")
    out = RUNS_CHECK if CHECK else ROOT / "results"; out.mkdir(parents=True, exist_ok=True)
    jobs = [("alarm_mois_ht21_03_mix.mp4", "HT21-03_경보_행안부기준_n_site_mix.mp4", "3,5"),
            ("demo_ht21_03_mix.mp4", "HT21-03_경보시연_n_site_mix.mp4", "1,1.67")]
    for name, show, lv in jobs:
        j = [py, str(ROOT / "src/crowd_alarm.py"), frames, str(out / name), "--model", "n_site_mix", "--conf", "0.17", "--levels", lv] \
            + (["--max-sec", "1"] if CHECK else [])
        p = subprocess.run(j, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if p.returncode:
            raise RuntimeError(f"{name} 실패: {(p.stderr or p.stdout)[-400:]}")
        if not CHECK:
            TEST_DIR.mkdir(exist_ok=True); shutil.copyfile(out / name, TEST_DIR / show)
        log(f"  영상 완료: {name}")
    j = [py, str(ROOT / "src/video_bench.py"), "render", "--force"] + (["--max-frames", "5"] if CHECK else [])
    p = subprocess.run(j, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode:
        raise RuntimeError(f"video_bench 실패: {(p.stderr or p.stdout)[-400:]}")
    log(f"  군중 영상 다시 만듦: " + str(len([l for l in p.stdout.splitlines() if l.startswith('영상 ')]) - 1) + "개")
    return {"retrack": "완료"}


def gen_bench(r, names):
    """일반 모델을 학습에 안 쓴 정답 있는 높은 카메라 영상에서: HT21-03 전체·MOT20-02·03·05 (video_bench 방식, 영상마다 200프레임).
    신뢰도 기준은 각 모델의 CrowdHuman 검증 기준(other_data에서 정한 값) — 새 장소에 그냥 설치한 상황."""
    import video_bench as VB, crowd_flow as cf, torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # other_ch는 names와 같은 순서로 들어 있음 (점검 모드에서는 키가 가중치 경로라 이름 대신 순서로 짝지음)
    confs = [v["used"]["conf"] for v in r["other_ch"].values()]
    models = {n: (YOLO(str(weights(n))), c, None) for n, c in zip(names, confs)}
    seqs = [s for s in VB.sequences() if s["name"] in ("HT21-03", "MOT20-02", "MOT20-03", "MOT20-05")]
    if CHECK:
        VB.MAX_EVAL = 3
    dm = cf.load_dm(dev); out = {}
    for s in seqs:
        e = VB.evaluate(s, models, dm, dev); out[s["name"]] = e["models"]
        log(f"  {s['name']}: " + " | ".join(f"{k} {v['ratio']:.0%} MAE {v['MAE']:.1f}" + (f" 재현율 {v['recall']:.1%} 정밀도 {v['precision']:.1%}" if "recall" in v else "")
                                           for k, v in e["models"].items()))
    r["gen_bench"] = out
    return r


def gen_compare(name, do_train):
    """E21~E23 공통: 학습 → 현장/처음 보는 장소 평가 → CrowdHuman·JHU(빽빽함별) → 높은 카메라 영상 4개. 비교 기준은 head_general"""
    do_train()
    r = evaluate(name, seen03=False)
    r = other_data(r, {"head_general": None, name: None}, cbins=True)
    return gen_bench(r, ["head_general", name])


def pseudo_data(teacher, tag):
    """자기 학습 2회차용: teacher 모델로 가짜 정답을 다시 만듦 (점검 모드면 영상마다 앞 30프레임만, data/pseudo_check)"""
    import pseudo_label as PL
    if CHECK:
        return PL.make(str(weights(teacher)), "check", limit=30)
    return PL.make(teacher, tag)


def eqprec(models):
    """GPU 대기 목록 2: YOLO26n vs head_base를 '같은 정밀도'로 맞춰 JHU 빽빽함별 재현율 비교 (E12는 기준이 달라 정밀도가 달랐음)"""
    import eval_unseen as U
    lim = 6 if CHECK else None
    models = {(str(weights(k)) if CHECK else k): v for k, v in models.items()}
    r = U.eval_jhu_eqprec(models, limit=lim)
    for k, v in r.items():
        for t, sc in v.items():
            log(f"  같은 정밀도 {t} {k}: 기준 {sc['conf']:.2f} 재현율 {sc['recall']:.1%} 정밀도 {sc['precision']:.1%} | 빽빽함별 "
                + " ".join(f"{kk} {x:.0%}" for kk, (x, n) in sc["c_recall"].items() if x is not None))
    return {"eqprec": r}


@contextlib.contextmanager
def masked_loss():
    """GPU 대기 목록 1의 ④ '손실에서 빼기': 클래스 1(ignore) 박스 안의 '배경' 앵커는 분류 손실을 0으로.
    Ultralytics v8DetectionLoss.get_assigned_targets_and_loss를 이 학습 동안만 바꿔 끼운다 (해설 문서 9절의 bce_loss 자리).
      - ignore 박스는 정답 목록에서 빼서 할당기(TaskAlignedAssigner)가 '머리'로 쓰지 않게 하고,
      - 앵커 중심이 ignore 박스 안이고 정답이 없는(target 합 0) 앵커만 bce 손실을 지운다 → 그 안의 진짜 머리를 '배경'으로 배우지 않음.
      - 근처 진짜 머리에 할당된 앵커(양성)는 그대로 학습."""
    import torch
    from ultralytics.utils import loss as L
    from ultralytics.utils.tal import make_anchors
    from ultralytics.utils.ops import xywh2xyxy
    orig = L.v8DetectionLoss.get_assigned_targets_and_loss

    class MaskedBCE(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.f = torch.nn.BCEWithLogitsLoss(reduction="none"); s.mask = None

        def forward(s, pred, target):
            l = s.f(pred, target)
            if s.mask is not None:
                l = l * (~(s.mask & (target.sum(-1) == 0)))[..., None].to(l.dtype)
            return l

    def patched(self, preds, batch, **kw):
        if not isinstance(self.bce, MaskedBCE):
            self.bce = MaskedBCE()
        self.bce.mask = None
        ign = batch["cls"].view(-1) == 1
        if bool(ign.any()):
            anc, st = make_anchors(preds["feats"], self.stride, 0.5); pts = (anc * st).float()
            imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=torch.float32) * self.stride[0]
            boxes = xywh2xyxy(batch["bboxes"][ign].to(self.device).float() * imgsz[[1, 0, 1, 0]])
            bi = batch["batch_idx"].view(-1)[ign].to(self.device).long()
            inside = ((pts[None, :, 0] >= boxes[:, None, 0]) & (pts[None, :, 0] <= boxes[:, None, 2]) &
                      (pts[None, :, 1] >= boxes[:, None, 1]) & (pts[None, :, 1] <= boxes[:, None, 3]))
            m = torch.zeros(preds["boxes"].shape[0], pts.shape[0], dtype=torch.bool, device=self.device)
            rows, cols = torch.nonzero(inside, as_tuple=True); m[bi[rows], cols] = True
            self.bce.mask = m
            keep = ~ign
            batch = {**batch, "cls": batch["cls"][keep], "bboxes": batch["bboxes"][keep], "batch_idx": batch["batch_idx"][keep]}
        return orig(self, preds, batch, **kw)

    L.v8DetectionLoss.get_assigned_targets_and_loss = patched
    try:
        yield
    finally:
        L.v8DetectionLoss.get_assigned_targets_and_loss = orig


# ---------- 점검 모드 (--check) ----------
# 밤에 맡기기 전에 실험마다 '1 epoch·학습 사진 2%'로 짧게 끝까지 돌려 본다.
# 데이터 경로·시작 가중치·GPU 메모리·평가 코드가 실제로 도는지 확인하는 용도 (2026-11-24: 데이터 경로가 옛 폴더라 밤새 실험 3개가 시작도 못 한 일 이후 추가).
# 결과는 runs/check/에만 쓰고 models/·summary.json은 건드리지 않는다. 앞 실험의 점검 결과를 다음 실험의 시작 가중치로 넘겨서 E5→E6→E7 같은 사슬도 확인한다.
CHECK = False
CHECKW = {}                       # 점검 때 만든 가중치: 이름 → 경로
RUNS_CHECK = ROOT / "runs/check"


def weights(name):
    """models/<name>.pt가 있으면 그것, 점검 모드에서 방금 만든 것이 있으면 그것"""
    p = MODELS / name if str(name).endswith(".pt") else MODELS / f"{name}.pt"
    if p.exists():
        return p
    stem = pathlib.Path(str(name)).stem
    if CHECK and stem in CHECKW:
        return CHECKW[stem]
    raise FileNotFoundError(f"시작 가중치 없음: {p}")


# ---------- 학습 ----------
def train(name, start, data, epochs, imgsz, batch, masked=False, **kw):
    """start 가중치에서 시작해 학습 → models/<name>.pt. 끊겼으면 last.pt에서 이어서. masked=True면 ignore 박스를 손실에서 뺌"""
    with (masked_loss() if masked else contextlib.nullcontext()):
        return _train(name, start, data, epochs, imgsz, batch, **kw)


def _train(name, start, data, epochs, imgsz, batch, **kw):
    if CHECK:
        args = dict(data=str(data), epochs=1, imgsz=imgsz, batch=batch, device=0, max_det=1000, workers=4,
                    project=str(RUNS_CHECK), name=name, exist_ok=True, seed=0, verbose=False, fraction=0.02, plots=False)
        args.update(kw)
        YOLO(str(weights(start))).train(**args)
        CHECKW[name] = RUNS_CHECK / name / "weights/best.pt"
        if not CHECKW[name].exists():
            raise FileNotFoundError(f"점검 학습 후 best.pt가 안 생김: {CHECKW[name]}")
        return
    if (MODELS / f"{name}.pt").exists():
        log(f"  {name}: 이미 있음 → 학습 건너뜀"); return
    last = RUNS / name / "weights/last.pt"
    if last.exists():
        log(f"  {name}: 끊긴 학습 이어서 (마지막으로 저장된 epoch부터)")
        try:
            YOLO(str(last)).train(resume=True)
        except Exception as e:                                # 학습은 끝났는데 복사 전에 멈춘 경우 → 이어 할 게 없음
            if "finished" not in str(e).lower() and "nothing to resume" not in str(e).lower():
                raise
            log(f"  {name}: 학습은 이미 끝나 있음 → best.pt만 복사")
    else:
        args = dict(data=str(data), epochs=epochs, imgsz=imgsz, batch=batch, device=0, max_det=1000, workers=4,
                    project=str(RUNS), name=name, exist_ok=True, seed=0, verbose=False)
        args.update(kw)
        tries = 0
        while True:
            try:
                if tries and last.exists():                   # 앞 시도가 중간까지 갔으면 이어서
                    YOLO(str(last)).train(resume=True)
                else:
                    YOLO(str(weights(start))).train(**args)
                break
            except Exception as e:
                msg = str(e).lower(); tries += 1
                import torch; torch.cuda.empty_cache()
                if "out of memory" in msg and args["batch"] > 2:   # GPU 메모리 부족 → batch 반으로 처음부터
                    shutil.rmtree(RUNS / name, ignore_errors=True)
                    args["batch"] //= 2; log(f"  {name}: GPU 메모리 부족 → batch {args['batch']}로 다시")
                elif "dataloader worker" in msg and tries <= 3:    # 데이터 로더가 순간 죽음 (2026-11-25 점검에서 한 번 생김) → 이어서 다시
                    args["workers"] = 2; log(f"  {name}: 데이터 로더 오류 → {tries}번째 다시 시도")
                else:
                    raise
    shutil.copy(RUNS / name / "weights/best.pt", MODELS / f"{name}.pt")


# ---------- 평가 ----------
def evaluate(name, imgsz=960, seen03=True):
    m = YOLO(str(weights(name)))
    r = {"model": name, "imgsz": imgsz}
    t0 = time.time()
    val03, test03, val02, all03 = (VAL03[:2], TEST03[:2], VAL02[:2], ALL03[:2]) if CHECK else (VAL03, TEST03, VAL02, ALL03)
    rv = T.run(m, "HT21-03", val03, imgsz, 0.5); rt = T.run(m, "HT21-03", test03, imgsz, 0.5)
    r["ms_per_img"] = (time.time() - t0) / (len(val03) + len(test03)) * 1000
    c = T.calib(rv); s = T.score(rt, c)
    s["fp_per_frame"] = sum(len(xy[cf >= c]) - T.match(xy[cf >= c], g) for xy, cf, g in rt) / len(rt)
    r["site"] = s
    c90 = next((c for c in np.arange(0.05, 0.95, 0.01) if T.score(rv, c)["precision"] >= 0.90), 0.9)
    r["site_p90"] = T.score(rt, c90)
    if not seen03:                                           # HT21-03을 학습에 안 쓴 모델만
        rv2 = T.run(m, "HT21-02", val02, imgsz, 0.5); c2 = T.calib(rv2)
        r["unseen"] = T.score(T.run(m, "HT21-03", all03, imgsz, 0.5), c2)
    log(f"  평가 {name}@{imgsz}: 현장 재현율 {s['recall']:.1%} 정밀도 {s['precision']:.1%} 헛박스 {s['fp_per_frame']:.0f}/프레임 MAE {s['MAE']:.1f}"
        f" | 정밀도90% 재현율 {r['site_p90']['recall']:.1%}" + (f" | 처음 보는 장소 재현율 {r['unseen']['recall']:.1%}" if "unseen" in r else ""))
    return r


# ---------- 실험 목록 (짧은 것부터) ----------
EXPS = [
    # id, 설명, 예상 분, 실행 함수
    ("E0", "기준선: 지금 모델들 같은 규칙으로 다시 평가", 5,
     lambda: [evaluate("head_base", seen03=False), evaluate("head_ht21", seen03=False), evaluate("head_site03")]),
    ("E1", "데이터 양: 현장 0~15초를 1프레임마다(375장)", 15,
     lambda: (train("n_site_all", "head_ht21.pt", site_data(1), 15, 960, 8, hsv_v=0.6), evaluate("n_site_all"))[1]),
    ("E2", "학습 길이: 현장 5프레임마다, 40 epoch", 15,
     lambda: (train("n_site_e40", "head_ht21.pt", site_data(5), 40, 960, 8, hsv_v=0.6), evaluate("n_site_e40"))[1]),
    ("E3", "입력 크기: HT21을 1280으로 추가 학습 (head_base에서)", 20,
     lambda: (train("n_ht21_1280", "head_base.pt", HT, 20, 1280, 4), evaluate("n_ht21_1280", 1280, seen03=False))[1]),
    ("E4", "입력 크기: 위 모델을 현장 적응 1280", 20,
     lambda: (train("n_site_1280", "n_ht21_1280.pt", site_data(5), 15, 1280, 4, hsv_v=0.6), evaluate("n_site_1280", 1280))[1]),
    ("E5", "모델 크기: YOLO11s를 CrowdHuman으로 학습 (가장 오래 걸림)", 200,
     lambda: (train("s_base", "yolo11s.pt", CH, 30, 960, 8), evaluate("s_base", seen03=False))[1]),
    ("E6", "모델 크기: s를 HT21로 추가 학습", 15,
     lambda: (train("s_ht21", "s_base.pt", HT, 20, 960, 4), evaluate("s_ht21", seen03=False))[1]),
    ("E7", "모델 크기: s를 현장 적응", 15,
     lambda: (train("s_site", "s_ht21.pt", site_data(5), 15, 960, 4, hsv_v=0.6), evaluate("s_site"))[1]),
    # ---- 2026-11-25 추가 (CLAUDE.md 'GPU 대기 목록') ----
    ("E8", "조합: 현장 375장 × 40 epoch (E1+E2)", 15,
     lambda: (train("n_site_all_e40", "head_ht21.pt", site_data(1), 40, 960, 8, hsv_v=0.6), evaluate("n_site_all_e40"))[1]),
    ("E9", "조합: YOLO11s + 현장 375장 (E1+E7)", 20,
     lambda: (train("s_site_all", "s_ht21.pt", site_data(1), 15, 960, 4, hsv_v=0.6), evaluate("s_site_all"))[1]),
    ("E10", "잊지 않게: 현장 375장 + HT21 + CrowdHuman 2,000장 (head_base에서) → 다른 데이터도 확인", 30,
     lambda: other_data(
         (train("n_site_mix", "head_base.pt", site_mix_data(), 15, 960, 8, hsv_v=0.6), evaluate("n_site_mix"))[1],
         {"head_base": 0.15, "n_site_all": 0.17, "n_site_mix": None})),
    ("E11", "영상 다시 뽑기: n_site_all 경보 시연 + 전환 영상(글자판 고침)", 15, videos),
    ("E12", "YOLO26n을 CrowdHuman으로 (head_base와 같은 조건) → 빽빽함별 비교", 120,
     lambda: other_data((train("head_y26", "yolo26n.pt", CH, 30, 960, 16), evaluate("head_y26", seen03=False))[1],
                        {"head_base": 0.15, "head_y26": None}, cbins=True)),
    # ---- 2026-11-25 밤 (GPU 대기 목록 1~4) : 중요한 것·짧은 것부터 ----
    ("E13", "새 바닥 설정(10m×30m 보정)으로 밀도·경보 평가 + 경보 시연 영상(n_site_mix, n_site_all) 다시", 30, floor_redo),
    ("E14", "YOLO26n vs head_base를 같은 정밀도(60%·75%)로 맞춰 JHU 빽빽함별 재현율", 25,
     lambda: eqprec({"head_base": None, "head_y26": None})),
    ("E15a", "YOLO26n 사슬 1: HT21로 추가 학습 (head_ht21과 같은 조건)", 10,
     lambda: (train("y26_ht21", "head_y26.pt", HT, 20, 960, 8), evaluate("y26_ht21", seen03=False))[1]),
    ("E15b", "YOLO26n 사슬 2: 현장 375장 적응 (n_site_all과 같은 조건)", 15,
     lambda: (train("y26_site_all", "y26_ht21.pt", site_data(1), 15, 960, 8, hsv_v=0.6), evaluate("y26_site_all"))[1]),
    # 무시 영역 처리 비교: 4가지 모두 yolo11n.pt에서 같은 조건(10 epoch·960·batch 16)으로 새로 학습 (head_base 30 epoch과는 따로 비교)
    ("E16a", "무시 영역 ② 회색 칠하기(지금 방식) 10 epoch — 비교 기준", 35,
     lambda: other_data((train("ign_gray", "yolo11n.pt", CH, 10, 960, 16), evaluate("ign_gray", seen03=False))[1], {"ign_gray": None})),
    ("E16b", "무시 영역 ① 라벨만 빼기 10 epoch", 35,
     lambda: other_data((train("ign_label", "yolo11n.pt", ROOT / "data/ign_label/ign_label.yaml", 10, 960, 16), evaluate("ign_label", seen03=False))[1], {"ign_label": None})),
    ("E16c", "무시 영역 ③ 회색 + 절반 넘게 덮인 라벨 빼기 10 epoch", 35,
     lambda: other_data((train("ign_half", "yolo11n.pt", ROOT / "data/ign_half/ign_half.yaml", 10, 960, 16), evaluate("ign_half", seen03=False))[1], {"ign_half": None})),
    ("E16d", "무시 영역 ④ 손실에서 빼기(직접 구현) 10 epoch", 35,
     lambda: other_data((train("ign_loss", "yolo11n.pt", ROOT / "data/ign_loss/ign_loss.yaml", 10, 960, 16, masked=True), evaluate("ign_loss", seen03=False))[1], {"ign_loss": None})),
    # ---- 2026-11-26 밤: E16에서 가장 좋았던 ④ 손실에서 빼기를 head_base와 같은 30 epoch로 본 학습 → 현장 적응까지 ----
    ("E17", "④ 손실에서 빼기 30 epoch 본 학습 (head_base와 같은 조건) → head_base와 비교", 100,
     lambda: other_data((train("head_ign", "yolo11n.pt", ROOT / "data/ign_loss/ign_loss.yaml", 30, 960, 16, masked=True), evaluate("head_ign", seen03=False))[1],
                        {"head_base": 0.15, "head_ign": None}, cbins=True)),
    ("E18", "head_ign에서 n_site_mix와 같은 방식으로 현장 적응 (현장 + HT21 + CrowdHuman 2,000장)", 20,
     lambda: other_data((train("ign_site_mix", "head_ign.pt", site_mix_data(), 15, 960, 8, hsv_v=0.6), evaluate("ign_site_mix"))[1],
                        {"n_site_mix": None, "ign_site_mix": None})),
    # ---- 2026-11-27: 깜박임 줄인 영상 + 처음 보는 장소용 일반 모델 ----
    ("E19", "간단 추적(깜박임 −67%) 넣고 경보 영상 2개 + 군중 영상 20개 다시 만들기", 40, retrack_videos),
    ("E20", "일반 머리 모델: YOLO11s + ④ + CrowdHuman + HT21(03 제외) + JHU train + 배경 조각 1,500 (make_general.py)", 280,
     lambda: gen_bench(other_data((train("head_general", "yolo11s.pt", ROOT / "data/general/general.yaml", 30, 960, 4, masked=True),
                                   evaluate("head_general", seen03=False))[1],
                                  {"head_base": 0.15, "head_ign": None, "n_site_mix": None, "head_general": None}, cbins=True),
                       ["head_base", "head_ign", "n_site_mix", "head_general"])),
    # ---- 2026-11-28: 처음 보는 곳 성능 최대로 (자기 학습 · 비교용 같은 길이 추가 학습 · 큰 모델) ----
    ("E21c", "비교용: head_general을 general 데이터만으로 10 epoch 더 (자기 학습 효과가 '더 오래 학습' 덕인지 가르기)", 70,
     lambda: gen_compare("head_more10", lambda: train("head_more10", "head_general.pt", ROOT / "data/general/general.yaml", 10, 960, 4, masked=True))),
    ("E21", "자기 학습 1회차: 정답 없는 높은 카메라 영상 6개(HT21-11~15, MOT20-08)의 가짜 정답(pseudo_label.py r1) + general → head_general에서 10 epoch", 75,
     lambda: gen_compare("head_ps1", lambda: train("head_ps1", "head_general.pt", ROOT / "data/pseudo_r1/pseudo.yaml", 10, 960, 4, masked=True))),
    ("E22", "자기 학습 2회차: head_ps1로 가짜 정답을 다시 만들어(r2) head_general에서 10 epoch", 85,
     lambda: gen_compare("head_ps2", lambda: train("head_ps2", "head_general.pt", pseudo_data("head_ps1", "r2"), 10, 960, 4, masked=True))),
    ("E23", "모델 크기 s → m: YOLO11m + ④ + general 데이터 30 epoch (batch 2, GPU 메모리 때문)", 420,
     lambda: gen_compare("head_general_m", lambda: train("head_general_m", "yolo11m.pt", ROOT / "data/general/general.yaml", 30, 960, 2, masked=True))),
]


def summary(res):
    rows = []
    for eid, desc, *_ in EXPS:
        for r in (res.get(eid, {}).get("result") or []):
            if not isinstance(r, dict) or "site" not in r: continue
            s, p, u = r["site"], r["site_p90"], r.get("unseen")
            rows.append(f"| {eid} | {r['model']}@{r['imgsz']} | {s['recall']:.1%} | {s['precision']:.1%} | {s['fp_per_frame']:.0f} | {s['MAE']:.1f} | "
                        f"**{p['recall']:.1%}** | {u['recall']:.1%} |" if u else
                        f"| {eid} | {r['model']}@{r['imgsz']} | {s['recall']:.1%} | {s['precision']:.1%} | {s['fp_per_frame']:.0f} | {s['MAE']:.1f} | "
                        f"**{p['recall']:.1%}** | 해당 없음 |")
    status = "\n".join(f"- {eid} {desc}: {res.get(eid, {}).get('status', '안 함')} ({res.get(eid, {}).get('minutes', 0):.0f}분)" for eid, desc, *_ in EXPS)
    other = []
    for eid, *_ in EXPS:
        for r in (res.get(eid, {}).get("result") or []):
            if isinstance(r, dict) and "other_ch" in r:
                for k, v in r["other_ch"].items():
                    j = r["other_jhu"][k]
                    other.append(f"| {eid} | {k} | {v['used']['conf']:.2f} | {v['used']['recall']:.1%} | {v['used']['precision']:.1%} | {v['used']['MAE']:.1f} | "
                                 f"{j['used']['recall']:.1%} | {j['used']['MAE']:.1f} |")
    md_other = ("\n## 다른 데이터 (학습에 안 쓴 CrowdHuman 검증 · JHU 500명 이하)\n\n| 실험 | 모델 | 기준 | CH 재현율 | CH 정밀도 | CH MAE | JHU 재현율 | JHU MAE |\n|---|---|---|---|---|---|---|---|\n"
                + "\n".join(other) + "\n") if other else ""
    md = ("# 밤샘 실험 결과\n\n시험 = HT21-03 25~40초 (기준은 16~24초에서). 굵은 열이 공정 비교(헛박스를 정밀도 90%로 맞춘 재현율).\n\n"
          "| 실험 | 모델@입력 | 재현율 | 정밀도 | 헛박스/프레임 | MAE | 정밀도90% 재현율 | 처음 보는 장소 재현율 |\n"
          "|---|---|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n" + md_other + "\n## 진행\n" + status + "\n")
    (OUT / "summary.md").write_text(md, encoding="utf-8")


def check(a):
    """--check: 아직 안 끝난 실험마다 1 epoch·학습 사진 2%로 끝까지 돌려 보고 통과/실패 표를 낸다 (보통 10~20분)."""
    global CHECK
    CHECK = True
    sj = OUT / "summary.json"
    done = json.loads(sj.read_text(encoding="utf-8")) if sj.exists() else {}
    rows, t_all = [], time.time()
    for eid, desc, mins, fn in EXPS:
        if a.only and eid != a.only: continue
        if done.get(eid, {}).get("status") == "완료" and not a.only:
            rows.append((eid, "건너뜀 (이미 완료)", 0)); continue
        log(f"[점검] {eid}: {desc}"); t = time.time()
        try:
            fn(); rows.append((eid, "통과", time.time() - t))
        except Exception as e:
            rows.append((eid, f"실패: {str(e).splitlines()[0][:150]}", time.time() - t))
            log(f"[점검] {eid} 실패:\n{traceback.format_exc()}")
    print("\n=== 점검 결과 (본 실행 전 확인) ===")
    for eid, st, sec in rows:
        print(f"{eid}  {st}  ({sec / 60:.1f}분)")
    ok = all(not st.startswith("실패") for _, st, _ in rows)
    print(f"총 {(time.time() - t_all) / 60:.1f}분 → " + ("모두 통과: run_overnight.bat로 본 실행해도 됨" if ok else "실패한 실험을 고친 뒤 다시 점검"))
    log(f"[점검] 끝: " + ", ".join(f"{e} {s.split(':')[0]}" for e, s, _ in rows))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--list", action="store_true"); ap.add_argument("--only")
    ap.add_argument("--check", action="store_true", help="본 실행 전에 실험마다 1 epoch씩 짧게 돌려 보기")
    ap.add_argument("--shutdown", action="store_true", help="다 끝나면(실패가 있어도) 5분 뒤 PC 종료. 취소: cmd에서 shutdown /a")
    a = ap.parse_args()
    if a.list:
        for eid, desc, mins, _ in EXPS: print(f"{eid} ({mins:3d}분 예상) {desc}")
        print(f"합계 약 {sum(e[2] for e in EXPS) / 60:.1f}시간"); return
    OUT.mkdir(parents=True, exist_ok=True)
    if a.check:
        return check(a)
    # 잠금: 이미 다른 창에서 돌고 있으면 두 번 돌지 않게 (재부팅 후 자동 시작 + 사람이 직접 실행이 겹칠 때)
    pidf = OUT / "running.pid"
    if pidf.exists():
        old = int(pidf.read_text() or 0)
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, old)    # 그 번호의 프로세스가 아직 살아 있나
        alive = False
        if h:
            code = ctypes.c_ulong(); ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
            alive = code.value == 259                                  # 259 = STILL_ACTIVE
            ctypes.windll.kernel32.CloseHandle(h)
        if alive and old != os.getpid():
            print(f"이미 실행 중(PID {old}) → 종료"); return
    pidf.write_text(str(os.getpid()))
    sj = OUT / "summary.json"
    res = json.loads(sj.read_text(encoding="utf-8")) if sj.exists() else {}
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)   # 잠들지 않게
    try:
        for eid, desc, mins, fn in EXPS:
            if a.only and eid != a.only: continue
            if res.get(eid, {}).get("status") == "완료" and not a.only: log(f"{eid} 이미 완료 → 건너뜀"); continue
            log(f"{eid} 시작: {desc} (예상 {mins}분)"); t = time.time()
            try:
                out = fn(); out = out if isinstance(out, list) else [out]
                res[eid] = {"status": "완료", "result": out, "minutes": (time.time() - t) / 60}
            except Exception as e:
                res[eid] = {"status": f"실패: {e}", "minutes": (time.time() - t) / 60}
                log(f"{eid} 실패:\n{traceback.format_exc()}")
            sj.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8"); summary(res)
            log(f"{eid} 끝 ({(time.time() - t) / 60:.0f}분)")
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)                   # 원래대로
        pidf.unlink(missing_ok=True)
    if not a.only and all(res.get(e[0], {}).get("status") == "완료" for e in EXPS):
        # 전부 끝났으면 재부팅 자동 시작 파일을 지움 (실패한 실험이 있으면 남겨 둠 → 다음 로그인 때 다시 시도)
        bat = pathlib.Path(os.environ["APPDATA"]) / "Microsoft/Windows/Start Menu/Programs/Startup/run_overnight.bat"
        bat.unlink(missing_ok=True)
        log("모든 실험 완료 → 시작프로그램에서 자동 실행 해제")
    log("전체 끝 → results/overnight/summary.md")
    if a.shutdown:
        log("--shutdown → 5분 뒤 PC 종료 예약 (취소: cmd에서 shutdown /a)")
        os.system('shutdown /s /t 300 /c "CrowdFace 밤샘 실험이 끝나 5분 뒤 컴퓨터를 끕니다. 취소: cmd에서 shutdown /a"')


if __name__ == "__main__":
    main()
