"""
처음 보는 장소용 '일반 머리 모델' 학습 데이터 → data/general/ (CPU, 약 5분)

왜: 현장 적응(n_site_mix)은 비슷한 카메라에서만 좋고, 앉은 사람·의자·화분이 있는 새 장면(MOT20-08)에서는
    놓치거나 헛박스를 낸다. 지금까지 가장 효과가 컸던 것은 '데이터 양·다양성'(현장 5배 → +7%p)이고,
    COCO 사물로 거르는 규칙(obj_filter.py)은 효과가 없었다 → 학습 데이터로 고친다.

구성 (클래스 0 head · 1 ignore — ④ 손실에서 빼기용, overnight.py masked=True로 학습):
  train
    - CrowdHuman 15,000장 (data/ign_loss 그대로: 원본 사진 + 무시 영역은 클래스 1)
    - HT21-01·02(앞 80%)·04 817장 (data/ht21_yolo, 위에서 본 군중)        ※ HT21-03은 시험용이라 뺌
    - JHU-CROWD++ train 중 1,500명 이하 2,154장 (여러 각도·날씨의 군중, 머리 박스 있음)  ※ test는 평가용이라 뺌
    - 사람 없는 배경 조각 1,500장 (CrowdHuman train 사진에서 어떤 사람·머리·무시 박스와도 안 겹치는 부분을 잘라냄,
      라벨 빈 파일 → '이건 머리가 아니다'를 배움. Ultralytics 권장 배경 비율 0~10%)
  val
    - CrowdHuman val 1,000장 + JHU val 1,500명 이하 483장 + HT21-02 뒤 20% 133장
      (한쪽만 잘하는 best.pt가 뽑히지 않게 섞음)
JHU 정답 형식: 한 줄 "x y w h o b" — x,y는 머리 박스 왼쪽 위(eval_dense.py와 같은 해석), o 가림 1~3, b 흐림.
JHU 1,500명 넘는 사진은 뺌: 머리가 몇 px라 박스 학습이 어렵고, 한 장에 박스가 수천 개면 GPU 메모리가 넘침
  (HT21에서 한 장 200개로도 batch 16이 느려졌음).
사용법: python src/make_general.py   → data/general/general.yaml
"""
import os, json, shutil, pathlib
import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "data/general"
JHU = ROOT / "data/jhu/jhu_crowd_v2.0"
RAW = ROOT / "data/crowdhuman"
MAX_JHU = 500          # 2026-11-27: 1,500이면 GPU 17GB(4070은 12GB) → epoch당 3시간이라 줄임
N_BG, BG_MIN = 1500, 320          # 배경 조각 수, 최소 한 변(px)
N_CH_VAL = 1000
rng = np.random.default_rng(0)


def link(src, dst):
    if not dst.exists():
        try: os.link(src, dst)
        except OSError: shutil.copyfile(src, dst)


def put(img, lab_text, sub, name):
    link(img, OUT / "images" / sub / name)
    (OUT / "labels" / sub / (pathlib.Path(name).stem + ".txt")).write_text(lab_text)


def jhu(split, sub):
    n = heads = 0
    for line in open(JHU / split / "image_labels.txt", encoding="utf-8"):
        f, cnt = line.strip().split(",")[:2]
        if int(cnt) > MAX_JHU:
            continue
        img = JHU / split / "images" / f"{f}.jpg"; W, H = Image.open(img).size
        g = np.loadtxt(JHU / split / "gt" / f"{f}.txt", ndmin=2).reshape(-1, 6)
        L = []
        for x, y, w, h, o, b in g:
            # JHU의 x,y는 머리 중심 (eval_unseen.py와 같음). 2026-11-28 고침: 예전엔 왼쪽 위로 잘못 읽어 박스가 반 칸 어긋났음
            x1, y1, x2, y2 = max(0, x - w / 2), max(0, y - h / 2), min(W, x + w / 2), min(H, y + h / 2)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            L.append(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        put(img, "\n".join(L), sub, f"jhu_{f}.jpg"); n += 1; heads += len(L)
    return n, heads


def backgrounds():
    """CrowdHuman train 사진에서 모든 박스(전신·머리·보이는 부분·mask)와 안 겹치는 직사각형을 잘라 저장"""
    d = OUT / "bg_src"; d.mkdir(exist_ok=True)
    recs = [json.loads(l) for l in open(RAW / "annotation_train.odgt", encoding="utf-8")]
    rng.shuffle(recs); n = 0
    for rec in recs:
        p = RAW / "Images" / (rec["ID"] + ".jpg")
        if not p.exists():
            continue
        im = Image.open(p); W, H = im.size
        occ = np.zeros((H, W), bool)
        for b in rec["gtboxes"]:
            for k in ("fbox", "hbox", "vbox"):
                if k in b:
                    x, y, w, h = b[k]; occ[max(0, y):max(0, y + h), max(0, x):max(0, x + w)] = True
        free = ~occ
        # 가장 큰 빈 직사각형을 대충 찾기: 무작위 시도 40번
        best = None
        for _ in range(40):
            w = int(rng.integers(BG_MIN, max(BG_MIN + 1, W // 2 + 1))); h = int(rng.integers(BG_MIN, max(BG_MIN + 1, H // 2 + 1)))
            if w > W or h > H:
                continue
            x = int(rng.integers(0, W - w + 1)); y = int(rng.integers(0, H - h + 1))
            if free[y:y + h, x:x + w].all() and (best is None or w * h > best[2] * best[3]):
                best = (x, y, w, h)
        if best is None:
            continue
        x, y, w, h = best
        out = d / f"bg_{rec['ID']}.jpg"
        im.convert("RGB").crop((x, y, x + w, y + h)).save(out, quality=92)
        put(out, "", "train", out.name); n += 1
        if n >= N_BG:
            break
    return n


def main():
    if (OUT / "general.yaml").exists():
        print("이미 있음:", OUT / "general.yaml"); return
    for sub in ("train", "val"):
        (OUT / "images" / sub).mkdir(parents=True, exist_ok=True); (OUT / "labels" / sub).mkdir(parents=True, exist_ok=True)
    st = {}
    # CrowdHuman train (④: 무시 영역 = 클래스 1)
    il = ROOT / "data/ign_loss"; n = 0
    for img in (il / "images/train").glob("*.jpg"):
        put(img, (il / "labels/train" / (img.stem + ".txt")).read_text(), "train", f"ch_{img.name}"); n += 1
    st["CrowdHuman train"] = n
    # CrowdHuman val 일부
    hy = ROOT / "data/head_yolo"; ims = sorted((hy / "images/val").glob("*.jpg"))
    for i in rng.choice(len(ims), N_CH_VAL, replace=False):
        lab = hy / "labels/val" / (ims[i].stem + ".txt")
        put(ims[i], lab.read_text() if lab.exists() else "", "val", f"ch_{ims[i].name}")
    st["CrowdHuman val"] = N_CH_VAL
    # HT21 (03 제외 — convert_ht21.py가 이미 01·04·02앞 → train, 02뒤 → val)
    for sub in ("train", "val"):
        n = 0
        for img in (ROOT / "data/ht21_yolo/images" / sub).glob("*.jpg"):
            put(img, (ROOT / "data/ht21_yolo/labels" / sub / (img.stem + ".txt")).read_text(), sub, f"ht_{img.name}"); n += 1
        st[f"HT21 {sub}"] = n
    # JHU
    st["JHU train (장, 머리)"] = jhu("train", "train")
    st["JHU val (장, 머리)"] = jhu("val", "val")
    # 배경
    st["배경 조각"] = backgrounds()
    (OUT / "general.yaml").write_text(f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: head\n  1: ignore\n", encoding="utf-8")
    (OUT / "stats.json").write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(st, ensure_ascii=False))


if __name__ == "__main__":
    main()
