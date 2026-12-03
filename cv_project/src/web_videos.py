"""
새 영상(무료 스톡 영상 Pexels)에 우리 머리 모델로 예측 돌리기 — 학습에 전혀 안 쓴 '처음 보는 장소' 시험 (2026-11-29)

왜: 메인 시연은 HT21-03이지만, 다른 장소에서도 되는지 보여 주려면 새 영상이 필요함.
    정답이 없으니 정확도 대신 ① 머리를 몇 명 찾았나 ② 기존 방법 DM-Count(밀도 지도) 인원과 비교 ③ 화면으로 눈 확인.
    Pexels 영상은 무료 사용 허락(Pexels License) — 단 GitHub에는 영상을 올리지 않음(data/ 제외).
단계:
  fetch  : 영상 번호 목록 → videos.pexels.com 원본 주소를 화질별로 찾아 받기 → data/web/p_<번호>.mp4
  screen : 영상마다 3장면에서 머리 수·머리 크기(px)·DM-Count 인원·카메라 고정 여부 → results/web/screen.json + 미리보기 그림
           우리 모델이 통하는 조건(실험으로 확인): 머리 높이 ≥ 12px, 카메라 고정, 실시간 속도(타임랩스 아님)
  render : 고른 영상에 예측 화면(머리 박스 + 탐지 인원 + DM-Count 참고 인원) → results/web/<이름>.mp4
사용법: python src/web_videos.py fetch|screen|render [번호 ...]
"""
import sys, json, pathlib, subprocess
import numpy as np, cv2

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
DATA, OUT = ROOT / "data/web", ROOT / "results/web"
MODEL, CONF, IMGSZ = "head_general_m", 0.14, 960
QUALS = [f"{k}_{w}_{h}_{f}fps" for k, w, h in (("hd", 1920, 1080), ("hd", 1080, 1920), ("uhd", 2560, 1440), ("hd", 1280, 720),
                                                 ("uhd", 3840, 2160), ("uhd", 2160, 3840), ("hd", 720, 1280))
         for f in (30, 25, 24, 60, 50)]
IDS = [27384913, 12699538, 6023186, 39649035, 35394328, 2097865, 19817134, 4834901, 6093091, 5631418, 4196258, 35224732,
       34381274, 5983185, 3318088, 3318078, 8301754, 5330838, 5514352, 13784411, 1191570, 854100, 5244195, 35446436,
       19743475, 5544073, 4200101, 16626218, 10329842, 19743527]


def fetch(ids):
    """화질 이름을 차례로 시험해 처음 받아지는 것(1080p 우선)을 받음. 4K는 너무 커서 1080p가 없을 때만"""
    DATA.mkdir(parents=True, exist_ok=True)
    for i in ids:
        f = DATA / f"p_{i}.mp4"
        if f.exists():
            continue
        for q in QUALS:
            url = f"https://videos.pexels.com/video-files/{i}/{i}-{q}.mp4"
            code = subprocess.run(["curl", "-s", "-o", "NUL", "-I", "-w", "%{http_code}", "--max-time", "8", url], capture_output=True, text=True).stdout
            if code == "200":
                subprocess.run(["curl", "-sSL", "-o", str(f), url]); print(i, q); break
        else:
            print(i, "받을 수 없음")


def static_score(cap, n):
    """카메라 고정 여부: 처음·중간·끝 장면의 윤곽선이 얼마나 겹치나 (사람은 움직여도 건물·도로 윤곽은 그대로) → 0~1"""
    ed = []
    for k in (0.05, 0.5, 0.95):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * k)); ok, fr = cap.read()
        g = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (480, 270)); ed.append(cv2.Canny(g, 80, 160) > 0)
    inter = [(ed[0] & e).sum() / max(1, (ed[0] | e).sum()) for e in ed[1:]]
    return float(min(inter))


def jump_score(cap, n, fps):
    """타임랩스 여부: 연속 두 프레임의 화소 차이 (실시간이면 작음). 사람 많은 화면에서 0.5초 간격 차이와 비교"""
    cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2); _, a = cap.read(); _, b = cap.read()
    cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2 + int(fps / 2)); _, c = cap.read()
    d = lambda x, y: float(np.abs(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(int) - cv2.cvtColor(y, cv2.COLOR_BGR2GRAY)).mean())
    return d(a, b) / max(d(a, c), 1e-6)                       # 실시간이면 1프레임 차이가 0.5초 차이보다 훨씬 작음(약 0.1~0.3)


def screen():
    from ultralytics import YOLO
    import crowd_flow as cf
    dev = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    m = YOLO(str(ROOT / "models" / f"{MODEL}.pt")); dm = cf.load_dm(dev)
    OUT.mkdir(parents=True, exist_ok=True); res = {}; tiles = []
    for f in sorted(DATA.glob("p_*.mp4")):
        cap = cv2.VideoCapture(str(f)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS) or 30
        W, H = int(cap.get(3)), int(cap.get(4))
        heads, hs, dms = [], [], []
        for k in (0.2, 0.5, 0.8):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * k)); ok, fr = cap.read()
            r = m.predict(fr, imgsz=IMGSZ, conf=CONF, max_det=3000, device=dev, verbose=False)[0]
            b = r.boxes.xyxy.cpu().numpy(); heads.append(len(b)); hs += list(b[:, 3] - b[:, 1])
            dms.append(float(cf.density(dm, fr, dev).sum()))
            if k == 0.5:
                im = fr.copy()
                for x1, y1, x2, y2 in b.astype(int):
                    cv2.rectangle(im, (x1, y1), (x2, y2), (0, 140, 255), max(1, W // 640))
                im = cv2.resize(im, (480, int(480 * H / W))) if W >= H else cv2.copyMakeBorder(cv2.resize(im, (152, 270)), 0, 0, 164, 164, 0)
                im = cv2.resize(im, (480, 270))
        st, jp = static_score(cap, n), jump_score(cap, n, fps)
        info = dict(크기=f"{W}x{H}", 초=round(n / fps, 1), 머리=int(np.mean(heads)), DM=int(np.mean(dms)),
                    비율=round(float(np.mean(heads) / max(np.mean(dms), 1)), 2), 머리높이px=round(float(np.median(hs)) if hs else 0, 1),
                    고정=round(st, 2), 끊김=round(jp, 2))
        info["적합"] = bool(info["머리높이px"] >= 12 and st >= 0.35 and jp < 0.5 and info["머리"] >= 15)
        res[f.stem] = info; print(f.stem, info)
        cv2.putText(im, f"{f.stem[2:]} head{info['머리']} DM{info['DM']} h{info['머리높이px']} st{st:.2f} j{jp:.2f}", (4, 18), 0, .5,
                    (0, 255, 0) if info["적합"] else (0, 0, 255), 2)
        tiles.append(im)
    (OUT / "screen.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(OUT / "screen.jpg"), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))


def render(names):
    """예측 화면: 머리 박스(간단 추적으로 깜박임 줄임) + 오른쪽 글자판(탐지 인원, DM-Count 참고, 머리 크기)"""
    from ultralytics import YOLO
    from PIL import Image, ImageDraw, ImageFont
    from box_track import BoxTracker
    import crowd_flow as cf
    dev = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    m = YOLO(str(ROOT / "models" / f"{MODEL}.pt")); dm = cf.load_dm(dev)
    Fb, Fr = "C:/Windows/Fonts/malgunbd.ttf", "C:/Windows/Fonts/malgun.ttf"
    F = lambda s, b=True: ImageFont.truetype(Fb if b else Fr, s)
    summary = {}
    for nm in names:
        src = DATA / f"{nm}.mp4"; cap = cv2.VideoCapture(str(src)); fps = cap.get(cv2.CAP_PROP_FPS) or 30
        trk = BoxTracker(); vw = None; dmn = None; cnt = []; i = 0
        while True:
            ok, fr = cap.read()
            if not ok or i / fps > 30:
                break
            r = m.predict(fr, imgsz=IMGSZ, conf=CONF, max_det=3000, device=dev, verbose=False)[0]
            b = trk.update(r.boxes.xyxy.cpu().numpy()) if len(r.boxes) else trk.update(np.zeros((0, 4)))
            if dmn is None or i % int(fps / 2) == 0:
                dmn = float(cf.density(dm, fr, dev).sum())
            cnt.append((len(b), dmn))
            H, W = fr.shape[:2]; s = 1080 / H; img = cv2.resize(fr, (int(W * s), 1080)); bb = np.asarray(b, float).reshape(-1, 4) * s
            for x1, y1, x2, y2 in bb.astype(int):
                cv2.rectangle(img, (x1, y1), (x2, y2), (52, 104, 235), 2, cv2.LINE_AA)
            P = 380; canvas = Image.new("RGB", (img.shape[1] + P, 1080), (17, 30, 50))
            canvas.paste(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), (0, 0)); dr = ImageDraw.Draw(canvas)
            x0 = img.shape[1] + 28; G, Wt = (150, 165, 185), (255, 255, 255)
            dr.text((x0, 30), "CrowdFace", font=F(28), fill=Wt); dr.text((x0 + 180, 38), f"{i / fps:.1f}초", font=F(18, False), fill=G)
            dr.text((x0, 100), "머리 탐지 (우리 모델)", font=F(18, False), fill=G); dr.text((x0, 124), f"{len(b)}명", font=F(40), fill=Wt)
            dr.text((x0, 200), "밀도 지도 DM-Count (참고)", font=F(18, False), fill=G); dr.text((x0, 224), f"{dmn:.0f}명", font=F(40), fill=Wt)
            dr.text((x0, 300), "처음 보는 장소 · 정답 없음", font=F(16, False), fill=G)
            dr.text((x0, 1080 - 40), f"Pexels {nm[2:]} · {MODEL}", font=F(14, False), fill=G)
            outp = OUT / f"{nm}.mp4"
            frame = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR); frame = frame[:, :frame.shape[1] // 2 * 2]
            if vw is None:
                vw = cv2.VideoWriter(str(outp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame.shape[1], 1080))
            vw.write(frame); i += 1
        vw.release(); c = np.array(cnt)
        summary[nm] = dict(프레임=i, 머리평균=round(float(c[:, 0].mean()), 1), DM평균=round(float(c[:, 1].mean()), 1),
                           비율=round(float(c[:, 0].mean() / max(c[:, 1].mean(), 1)), 2))
        print(nm, summary[nm])
    (OUT / "render.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    a = sys.argv[1:]
    cmd = a[0] if a else "screen"
    if cmd == "fetch":
        fetch([int(x) for x in a[1:]] or IDS)
    elif cmd == "screen":
        screen()
    else:
        render(a[1:])
