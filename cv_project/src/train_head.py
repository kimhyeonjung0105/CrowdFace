"""머리 탐지 학습 (추가 기능 Y①) — 이 PC의 GPU(RTX 4070)로 학습.

usage: python src/train_head.py base|p2|ht21|mix|y26 [epochs=30] [imgsz=960] [batch=16]
  y26  : 비교 실험. YOLO26n(COCO, NMS 없는 end2end 구조)에서 base와 같은 조건으로 학습 → models/head_y26.pt
         예: python src/train_head.py y26 30 960 16   (X 전신 탐지는 그대로 YOLO11)
  mix  : head_base.pt에서 시작해 CrowdHuman 일부 + HT21을 섞어 추가 학습 → models/head_mix.pt
         데이터는 먼저 python src/make_mix.py 로 만든다. 예: python src/train_head.py mix 10 960 8
  ht21 : head_base.pt에서 시작해 HT21 현장 영상(위에서 내려다본 군중)으로 추가 학습(파인튜닝) → models/head_ht21.pt
         데이터는 먼저 python src/convert_ht21.py 로 만든다.
  base : 원본 YOLO11n 구조. yolo11n.pt(COCO)를 불러오면 Ultralytics가 Detect 층의 클래스 출력만
         80 → 1('head')로 새로 만들고, 나머지 층은 COCO 가중치에서 시작한다(전이학습).
  p2   : 우리가 직접 수정한 구조(models/head_p2.yaml, 작은 머리용 P2 탐지층 추가).
         구조를 만든 뒤 yolo11n.pt에서 모양이 맞는 층(백본 등)만 옮겨 받는다(297/593 항목).
결과: runs/head/head_<base|p2>/weights/best.pt  → 끝나면 models/head_<base|p2>.pt 로 복사됨
중간에 끊기면 같은 명령에 resume을 붙여 이어서 학습: python src/train_head.py base resume

두 모델을 공정하게 비교하려면 epochs·imgsz·batch를 똑같이 쓴다.
"""
import sys, shutil, pathlib as _pl
ROOT = _pl.Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
DATA = ROOT / "data" / "head_yolo" / "head.yaml"
PROJECT = ROOT / "runs" / "head"
from ultralytics import YOLO


def main():
    kind = sys.argv[1]                                   # base | p2
    name = f"head_{kind}"
    last = PROJECT / name / "weights" / "last.pt"

    if len(sys.argv) > 2 and sys.argv[2] == "resume":    # 끊긴 학습 이어서
        YOLO(str(last)).train(resume=True)
    else:
        epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 30
        imgsz = int(sys.argv[3]) if len(sys.argv) > 3 else 960   # 머리가 작아서 기본 640보다 크게
        batch = int(sys.argv[4]) if len(sys.argv) > 4 else 16    # GPU 메모리 부족하면 8
        data = DATA
        if kind == "base":
            model = YOLO(str(MODELS / "yolo11n.pt"))
        elif kind == "y26":    # 비교용: 최신 YOLO26n(COCO)에서 같은 조건으로 학습. NMS 없는 구조(end2end)가 겹친 머리에 나은지 본다
            model = YOLO(str(MODELS / "yolo26n.pt"))
        elif kind == "p2":
            model = YOLO(str(MODELS / "head_p2.yaml")).load(str(MODELS / "yolo11n.pt"))
        elif kind == "ht21":   # CrowdHuman으로 배운 head_base에서 시작해 위에서 내려다본 거리 영상(HT21-01·02·04)으로 추가 학습
            model = YOLO(str(MODELS / "head_base.pt"))
            data = ROOT / "data" / "ht21_yolo" / "ht21.yaml"            # src/convert_ht21.py가 만듦 (HT21-03은 시험용이라 제외)
        else:   # mix: head_ht21이 HT21 장소에 쏠린 문제(검증 90% vs 시험 66%) → CrowdHuman 일부 + HT21을 섞어 head_base에서 다시 추가 학습
            model = YOLO(str(MODELS / "head_base.pt"))
            data = ROOT / "data" / "mix_yolo" / "mix.yaml"              # src/make_mix.py가 만듦 (라벨 정리 포함)
        extra = {}
        if kind == "mix":
            # hsv_v 0.4→0.6: 밝기를 더 크게 흔들어 어두운 뒤통수·그늘진 머리를 더 보게 함 (시연 영상에서 놓친 주원인)
            # scale 0.5→0.6: 확대·축소 폭을 넓혀 카메라 높이가 다른 장소에도 통하게 함
            # workers 2: 게임 등과 같이 쓸 때 CPU·메모리 부담을 줄임
            extra = dict(hsv_v=0.6, scale=0.6, workers=2)
        # max_det: 검증 때 한 장에 300개까지만 보는 기본값 → HT21은 한 장에 300명 넘는 사진이 있어 늘림
        args = dict(data=str(data), epochs=epochs, imgsz=imgsz, batch=batch, device=0, max_det=1000,
                    workers=4, project=str(PROJECT), name=name, exist_ok=True, seed=0)
        args.update(extra)
        model.train(**args)

    best = PROJECT / name / "weights" / "best.pt"
    shutil.copy(best, MODELS / f"{name}.pt")
    print("완료:", MODELS / f"{name}.pt")


if __name__ == "__main__":   # Windows에서 데이터 로더(멀티프로세스)를 쓰려면 꼭 필요
    main()
