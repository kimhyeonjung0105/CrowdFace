"""최종 머리 모델(head_general_m) 학습: YOLO11m + 무시 영역 '손실에서 빼기'(④).

usage: python src/train_final.py [epochs 30] [imgsz 960] [batch 2]
  준비: convert_crowdhuman.py → make_ignore_variants.py → convert_ht21.py → make_general.py  (→ data/general/general.yaml)
  결과: runs/head/head_general_m/weights/best.pt → models/head_general_m.pt
  RTX 4070(12GB)에서 batch 2, 약 6시간. 인원 세기용 신뢰도 기준은 CrowdHuman 검증에서 정한 0.14.

④ 손실에서 빼기 (Ultralytics에 없는 기능이라 직접 구현):
  CrowdHuman의 무시 영역(포스터·마네킹·너무 빽빽해 라벨을 못 단 군중)은 라벨에 클래스 1('ignore') 박스로 적혀 있다.
  학습 중 배치마다
    - ignore 박스는 정답 목록에서 빼서 할당기(TaskAlignedAssigner)가 '머리'로 쓰지 않게 하고,
    - 앵커 중심이 ignore 박스 안이고 정답 점수가 0인(배경) 앵커만 분류(BCE) 손실을 0으로 만든다.
  → 사진은 원본 그대로 쓰면서, 그 안의 진짜 머리를 '배경'으로 잘못 배우는 벌만 없앤다.
    근처 진짜 머리에 할당된 앵커(양성)와 박스·DFL 손실은 그대로.
"""
import contextlib, shutil, sys, pathlib
import torch
from ultralytics import YOLO

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data/general/general.yaml"
NAME = "head_general_m"


@contextlib.contextmanager
def masked_loss():
    """v8DetectionLoss.get_assigned_targets_and_loss를 이 학습 동안만 바꿔 끼운다 (원본 파일은 고치지 않음)."""
    from ultralytics.utils import loss as L
    from ultralytics.utils.tal import make_anchors
    from ultralytics.utils.ops import xywh2xyxy
    orig = L.v8DetectionLoss.get_assigned_targets_and_loss

    class MaskedBCE(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.f = torch.nn.BCEWithLogitsLoss(reduction="none"); s.mask = None

        def forward(s, pred, target):
            l = s.f(pred, target)                                             # (batch, 앵커 수, 클래스 수)
            if s.mask is not None:                                            # 무시 영역 안 + 배경인 앵커만 0
                l = l * (~(s.mask & (target.sum(-1) == 0)))[..., None].to(l.dtype)
            return l

    def patched(self, preds, batch, **kw):
        if not isinstance(self.bce, MaskedBCE):
            self.bce = MaskedBCE()
        self.bce.mask = None
        ign = batch["cls"].view(-1) == 1
        if bool(ign.any()):
            anc, st = make_anchors(preds["feats"], self.stride, 0.5); pts = (anc * st).float()   # 앵커 중심 (입력 픽셀)
            imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=torch.float32) * self.stride[0]
            boxes = xywh2xyxy(batch["bboxes"][ign].to(self.device).float() * imgsz[[1, 0, 1, 0]])
            bi = batch["batch_idx"].view(-1)[ign].to(self.device).long()                       # 박스가 속한 사진 번호
            inside = ((pts[None, :, 0] >= boxes[:, None, 0]) & (pts[None, :, 0] <= boxes[:, None, 2]) &
                      (pts[None, :, 1] >= boxes[:, None, 1]) & (pts[None, :, 1] <= boxes[:, None, 3]))
            m = torch.zeros(preds["boxes"].shape[0], pts.shape[0], dtype=torch.bool, device=self.device)
            rows, cols = torch.nonzero(inside, as_tuple=True); m[bi[rows], cols] = True
            self.bce.mask = m                                                 # (batch, 앵커 수) bool
            keep = ~ign
            batch = {**batch, "cls": batch["cls"][keep], "bboxes": batch["bboxes"][keep], "batch_idx": batch["batch_idx"][keep]}
        return orig(self, preds, batch, **kw)

    L.v8DetectionLoss.get_assigned_targets_and_loss = patched
    try:
        yield
    finally:
        L.v8DetectionLoss.get_assigned_targets_and_loss = orig


def main():
    epochs, imgsz, batch = (int(x) for x in (sys.argv[1:] + ["30", "960", "2"][len(sys.argv) - 1:])[:3])
    runs = ROOT / "runs/head"
    last = runs / NAME / "weights/last.pt"
    with masked_loss():
        if last.exists():                                                    # 끊긴 학습은 이어서
            YOLO(str(last)).train(resume=True)
        else:
            start = ROOT / "models/yolo11m.pt"                               # 없으면 Ultralytics가 COCO 가중치를 받음
            YOLO(str(start) if start.exists() else "yolo11m.pt").train(
                data=str(DATA), epochs=epochs, imgsz=imgsz, batch=batch, device=0, max_det=1000, workers=4,
                project=str(runs), name=NAME, exist_ok=True, seed=0, verbose=False)
    shutil.copyfile(runs / NAME / "weights/best.pt", ROOT / f"models/{NAME}.pt")
    print("저장:", ROOT / f"models/{NAME}.pt")


if __name__ == "__main__":
    main()
