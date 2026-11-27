"""현장 적응 학습: 새 카메라를 설치한 뒤 '그 화면 몇 장'에 라벨을 달아 짧게 추가 학습하면 얼마나 오르나.

사용법: python src/site_adapt.py [epochs=15]

왜 이렇게 했나
- 다른 데이터를 섞어도(make_mix) 시연 영상 HT21-03은 안 올랐다 → 그 장면만의 모습(겨울 검은 외투·뒤통수, 위에서 본 각도)을 배워야 함.
  실제 CCTV도 설치 후 그 화면 몇 분 분량에 라벨을 달아 맞추는 게 현실적이다. 이것을 흉내 낸다.
- HT21-03(40초)을 시간으로 나눠 겹치지 않게 쓴다.
    학습: 0~15초 (5프레임마다 1장 = 75장) + 기존 HT21 학습 데이터(잊지 않게)
    검증: 16~24초 (best.pt 고르기, 신뢰도 기준 정하기)
    시험: 25~40초 (결과만 확인)
  같은 장소라 '처음 보는 장소' 성능은 아니다 → 발표 때 '현장 적응 후'라고 밝힐 것.
- 검은 옷·배낭을 머리로 착각하는 헛박스는 정밀도(찾은 박스 중 진짜 머리 비율)로 본다.
"""
import json, os, pathlib, shutil, sys
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import convert_ht21 as C
import tune_infer as T
from ultralytics import YOLO

OUT = ROOT / "data/site03_yolo"
FPS = 25
TRAIN = list(range(1, 15 * FPS + 1))[::5]           # 0~15초 → 75장
VAL = list(range(16 * FPS + 1, 24 * FPS + 1))[::5]  # 16~24초 → 40장
TEST = list(range(25 * FPS + 1, 1001))[::5]         # 25~40초 → 75장


def build():
    for d in ("images/train", "images/val", "labels/train", "labels/val"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    C.OUT = OUT                                           # convert_ht21의 변환 함수를 그대로 쓰되 저장 위치만 바꿈
    n, h = C.convert("HT21-03", TRAIN, "train"); print(f"HT21-03 0~15초 → 학습 {n}장, 머리 {h:,}개")
    n, h = C.convert("HT21-03", VAL, "val"); print(f"HT21-03 16~24초 → 검증 {n}장, 머리 {h:,}개")
    old = ROOT / "data/ht21_yolo"
    for img in (old / "images/train").glob("*.jpg"):     # 기존 HT21 학습 데이터 (하드링크)
        dst = OUT / "images/train" / img.name
        if not dst.exists():
            try: os.link(img, dst)
            except OSError: shutil.copyfile(img, dst)
        shutil.copyfile(old / "labels/train" / (img.stem + ".txt"), OUT / "labels/train" / (img.stem + ".txt"))
    (OUT / "site03.yaml").write_text(f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: head\n", encoding="utf-8")


def evaluate(name):
    m = YOLO(str(ROOT / "models" / f"{name}.pt"))
    rv = T.run(m, "HT21-03", VAL, 960, 0.5); c = T.calib(rv)      # 기준은 검증 구간(16~24초)에서
    rt = T.run(m, "HT21-03", TEST, 960, 0.5); s = T.score(rt, c)
    fp = sum(len(xy[cf >= c]) - T.match(xy[cf >= c], g) for xy, cf, g in rt) / len(rt)
    s["fp_per_frame"] = fp
    print(f"{name:13s} 기준 {c:.2f} | 시험(25~40초) 재현율 {s['recall']:.1%} 정밀도 {s['precision']:.1%} 찾은 {s['found']:.0%} MAE {s['MAE']:.1f} 헛박스/프레임 {fp:.1f}")
    return s


def main():
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    build()
    YOLO(str(ROOT / "models/head_ht21.pt")).train(
        data=str(OUT / "site03.yaml"), epochs=epochs, imgsz=960, batch=8, device=0, max_det=1000, workers=2,
        hsv_v=0.6, project=str(ROOT / "runs/head"), name="head_site03", exist_ok=True, seed=0, verbose=False)
    shutil.copy(ROOT / "runs/head/head_site03/weights/best.pt", ROOT / "models/head_site03.pt")
    res = {k: evaluate(k) for k in ("head_base", "head_ht21", "head_site03")}
    (ROOT / "results/site_adapt").mkdir(parents=True, exist_ok=True)
    json.dump(res, open(ROOT / "results/site_adapt/HT21-03.json", "w"), indent=1)


if __name__ == "__main__":
    main()
