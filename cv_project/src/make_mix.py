"""재학습용 섞은 데이터: CrowdHuman 일부 + HT21(위에서 본 거리), 라벨 정리 포함 → data/mix_yolo/

사용법: python src/make_mix.py [CrowdHuman 학습 장수=5000] [CrowdHuman 검증 장수=1000]

왜 이렇게 했나
- head_ht21은 HT21만으로 추가 학습해서 그 장소에 쏠렸다: 검증(HT21-02, 같은 장소) 재현율 90% vs 시험(HT21-03, 다른 장소) 66%.
  → 여러 장소·각도의 CrowdHuman을 함께 넣어 '처음 보는 장소'에도 통하게 한다.
- 라벨 정리: convert_crowdhuman.py는 머리 '중심'이 회색 칸 안일 때만 라벨을 뺐다.
  중심은 밖이지만 회색이 절반 넘게 덮은 머리는 '회색인데 머리'라고 잘못 배우게 하므로 여기서 뺀다 (CLAUDE.md 7절 ③).
- 사진은 하드링크로 연결해 디스크를 거의 쓰지 않는다 (같은 C: 드라이브, 실패하면 복사).
- HT21-03은 넣지 않는다 (시험용).
"""
import json, os, random, shutil, sys, pathlib
import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
CH = ROOT / "data/crowdhuman"
HY = ROOT / "data/head_yolo"        # convert_crowdhuman.py 결과 (회색 칠한 사진)
HT = ROOT / "data/ht21_yolo"        # convert_ht21.py 결과
OUT = ROOT / "data/mix_yolo"
MIN_SIZE = 2


def clip(x, y, w, h, W, H):
    x1, y1, x2, y2 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    return None if x2 - x1 < MIN_SIZE or y2 - y1 < MIN_SIZE else (int(x1), int(y1), int(x2), int(y2))


def link(src, dst):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def crowdhuman(odgt, subset, n, seed=0):
    recs = [json.loads(l) for l in open(odgt, encoding="utf-8")]
    random.Random(seed).shuffle(recs)
    kept = dropped = imgs = 0
    for rec in recs:
        if imgs >= n:
            break
        img = HY / "images" / subset / (rec["ID"] + ".jpg")
        if not img.exists():
            continue
        W, H = Image.open(img).size
        heads, ign = [], []
        for b in rec["gtboxes"]:                                       # convert_crowdhuman.py와 같은 규칙
            if b["tag"] == "mask":
                ign.append(b["fbox"]); continue
            if b.get("head_attr", {}).get("ignore") == 1 or b.get("extra", {}).get("ignore") == 1:
                ign.append(b["hbox"]); continue
            heads.append(b["hbox"])
        mask = np.zeros((H, W), bool)
        for r in ign:
            c = clip(*r, W, H)
            if c:
                mask[c[1]:c[3], c[0]:c[2]] = True
        lines = []
        for h in heads:
            c = clip(*h, W, H)
            if not c:
                continue
            x1, y1, x2, y2 = c
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if mask[min(int(cy), H - 1), min(int(cx), W - 1)]:            # 기존 규칙: 중심이 회색 → 뺌
                continue
            if mask[y1:y2, x1:x2].mean() >= 0.5:                        # 새 규칙: 회색이 절반 넘게 덮음 → 뺌
                dropped += 1; continue
            lines.append(f"0 {cx / W:.6f} {cy / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
            kept += 1
        name = "ch_" + img.name
        link(img, OUT / "images" / subset / name)
        (OUT / "labels" / subset / (pathlib.Path(name).stem + ".txt")).write_text("\n".join(lines))
        imgs += 1
    print(f"CrowdHuman {subset}: 사진 {imgs}장, 머리 {kept}개, 회색 절반 넘게 덮여 뺀 머리 {dropped}개")


def ht21(subset):
    n = 0
    for img in sorted((HT / "images" / subset).glob("*.jpg")):
        name = "ht_" + img.name
        link(img, OUT / "images" / subset / name)
        shutil.copyfile(HT / "labels" / subset / (img.stem + ".txt"), OUT / "labels" / subset / (pathlib.Path(name).stem + ".txt"))
        n += 1
    print(f"HT21 {subset}: 사진 {n}장")


def main():
    n_tr = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    n_va = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    for d in ("images/train", "images/val", "labels/train", "labels/val"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    crowdhuman(CH / "annotation_train.odgt", "train", n_tr)
    crowdhuman(CH / "annotation_val.odgt", "val", n_va)
    ht21("train"); ht21("val")
    (OUT / "mix.yaml").write_text(f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: head\n", encoding="utf-8")
    print("설정:", OUT / "mix.yaml")


if __name__ == "__main__":
    main()
