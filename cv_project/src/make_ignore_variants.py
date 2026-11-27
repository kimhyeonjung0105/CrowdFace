"""무시 영역(ignore) 처리 3가지 비교용 학습 데이터 만들기 (CLAUDE.md 'GPU 대기 목록' 1번, CPU만, 약 3분).

사용법: python src/make_ignore_variants.py
결과:   data/ign_label/, data/ign_half/, data/ign_loss/ (각각 <이름>.yaml). 검증은 모두 data/head_yolo/val을 같이 씀.

왜 비교하나
- CrowdHuman에는 '무시 영역'이 있다: tag "mask"(포스터·마네킹·너무 빽빽해 라벨을 못 단 군중)와 ignore=1인 머리.
  그 안에도 진짜 머리가 있는데 라벨이 없으므로, 그냥 두면 모델은 '머리인데 머리 아니라고' 배운다.
- 지금(head_base)은 ② 회색 칠하기를 썼다. 다른 방법보다 나은지 확인한 적이 없어서 같은 조건으로 학습해 비교한다.
    ① ign_label : 무시 영역 라벨만 빼고 사진은 그대로 (가장 단순, 머리가 '배경'으로 학습될 위험)
    ② head_yolo : 회색(114)으로 칠하고, 중심이 회색 안인 머리 라벨도 뺌 (지금 방식, convert_crowdhuman.py)
    ③ ign_half  : ② + 회색이 머리 박스를 절반 넘게 덮으면 그 라벨도 뺌 (make_mix.py와 같은 규칙, 약 0.35%)
    ④ ign_loss  : 사진은 그대로, 무시 영역을 클래스 1('ignore') 박스로 적어 두고 학습 때 손실에서 뺌
                  (overnight.py의 masked_loss: 그 영역 안의 '배경' 앵커는 분류 손실 0. Ultralytics에는 없는 기능이라 직접 구현)
- 사진은 하드링크로 연결해 디스크를 거의 안 씀. CrowdHuman 파생물이라 data/(Git 제외)에만 둔다.
"""
import json, os, pathlib, shutil, sys
import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW = ROOT / "data/crowdhuman"
HY = ROOT / "data/head_yolo"
MIN = 2


def link(src, dst):
    if not dst.exists():
        try: os.link(src, dst)
        except OSError: shutil.copyfile(src, dst)


def clip(x, y, w, h, W, H):
    x1, y1, x2, y2 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    return None if x2 - x1 < MIN or y2 - y1 < MIN else (x1, y1, x2, y2)


def yolo(c, W, H, k=0):
    x1, y1, x2, y2 = c
    return f"{k} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"


def main():
    outs = {k: ROOT / f"data/{k}" for k in ("ign_label", "ign_half", "ign_loss")}
    for k, d in outs.items():
        (d / "images/train").mkdir(parents=True, exist_ok=True); (d / "labels/train").mkdir(parents=True, exist_ok=True)
        names = "names:\n  0: head\n  1: ignore\n" if k == "ign_loss" else "names:\n  0: head\n"
        (d / f"{k}.yaml").write_text(f"path: {d.as_posix()}\ntrain: images/train\nval: {(HY / 'images/val').as_posix()}\n{names}", encoding="utf-8")
    stat = {k: [0, 0] for k in outs}                     # 머리 라벨 수, 무시 박스 수
    n = 0
    for line in open(RAW / "annotation_train.odgt", encoding="utf-8"):
        rec = json.loads(line)
        gray_img = HY / "images/train" / (rec["ID"] + ".jpg")
        raw_img = RAW / "Images" / (rec["ID"] + ".jpg")
        if not gray_img.exists() or not raw_img.exists():           # 우리 학습 15,000장에 든 사진만
            continue
        W, H = Image.open(raw_img).size
        heads, ign = [], []
        for b in rec["gtboxes"]:                                       # convert_crowdhuman.py와 같은 구분
            if b["tag"] == "mask":
                ign.append(b["fbox"]); continue
            if b.get("head_attr", {}).get("ignore") == 1 or b.get("extra", {}).get("ignore") == 1:
                ign.append(b["hbox"]); continue
            heads.append(b["hbox"])
        heads = [c for c in (clip(*h, W, H) for h in heads) if c]
        ign = [c for c in (clip(*r, W, H) for r in ign) if c]
        mask = np.zeros((H, W), bool)
        for x1, y1, x2, y2 in ign:
            mask[y1:y2, x1:x2] = True
        L = {"ign_label": [yolo(c, W, H) for c in heads], "ign_half": [],
             "ign_loss": [yolo(c, W, H) for c in heads] + [yolo(c, W, H, 1) for c in ign]}
        for c in heads:                                                # ③ 중심 규칙 + 절반 규칙
            x1, y1, x2, y2 = c
            if mask[min(int((y1 + y2) / 2), H - 1), min(int((x1 + x2) / 2), W - 1)] or mask[y1:y2, x1:x2].mean() >= 0.5:
                continue
            L["ign_half"].append(yolo(c, W, H))
        for k, d in outs.items():
            link(gray_img if k == "ign_half" else raw_img, d / "images/train" / raw_img.name)
            (d / "labels/train" / (raw_img.stem + ".txt")).write_text("\n".join(L[k]))
            stat[k][0] += sum(1 for s in L[k] if s[0] == "0"); stat[k][1] += sum(1 for s in L[k] if s[0] == "1")
        n += 1
        if n % 3000 == 0:
            print(f"  {n}장", flush=True)
    base = sum(len(p.read_text().splitlines()) for p in (HY / "labels/train").glob("*.txt"))
    print(f"사진 {n}장 | 머리 라벨: ② 지금(head_yolo) {base:,} · ① 라벨만 빼기 {stat['ign_label'][0]:,} · "
          f"③ 절반 규칙 {stat['ign_half'][0]:,} · ④ 손실에서 빼기 {stat['ign_loss'][0]:,} (+ 무시 박스 {stat['ign_loss'][1]:,})")


if __name__ == "__main__":
    main()
