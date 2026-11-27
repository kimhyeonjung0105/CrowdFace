"""
간단 추적으로 박스 깜박임 줄이기 (영상 전용, 학습 없음).

왜 (check_flicker.py, HT21-03 25~40초): 놓친 프레임의 76%는 신뢰도가 기준 바로 아래로 잠깐 내려간 것,
    헛박스의 78%는 1~2프레임만 번쩍 나타난 것. → 프레임끼리 박스를 이어 주면 둘 다 줄어든다.
규칙:
  - 이전 프레임의 박스(트랙)와 IoU 0.3 이상인 새 박스를 큰 IoU 순으로 1:1 짝지어 같은 머리로 본다.
  - 3프레임 이상 잡힌 트랙만 화면·인원에 넣는다 → 번쩍 헛박스 제거 (새 머리는 0.1초 늦게 나타남).
  - 짝을 못 찾은 트랙은 2프레임까지 마지막 위치로 유지 → 기준선 출렁임으로 인한 깜박임 제거.
결과 (시뮬레이션): 깜박임 6.4 → 2.1회/프레임, 재현율 84.0 → 83.6%, 정밀도 84.1 → 85.7%.
"""
import numpy as np


def iou_mat(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


class BoxTracker:
    def __init__(self, age_min=3, hold=2, iou=0.3):
        self.age_min, self.hold, self.iou = age_min, hold, iou
        self.tracks = []            # [박스 xyxy, 잡힌 횟수, 연속으로 놓친 횟수]

    def update(self, boxes):
        """boxes [N,4] (이미 신뢰도 기준을 넘은 박스) → 화면·인원에 쓸 박스 [M,4]"""
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        used_t, used_b = set(), set()
        if self.tracks and len(boxes):
            m = iou_mat(boxes, np.array([t[0] for t in self.tracks]))
            bi, ti = np.nonzero(m >= self.iou)
            for k in np.argsort(-m[bi, ti]):
                p, t = bi[k], ti[k]
                if p in used_b or t in used_t:
                    continue
                used_b.add(p); used_t.add(t)
                self.tracks[t] = [boxes[p], self.tracks[t][1] + 1, 0]
        for t in range(len(self.tracks)):
            if t not in used_t:
                self.tracks[t][2] += 1
        self.tracks = [t for t in self.tracks if t[2] <= self.hold]
        self.tracks += [[boxes[p], 1, 0] for p in range(len(boxes)) if p not in used_b]
        out = [t[0] for t in self.tracks if t[1] >= self.age_min]
        return np.array(out).reshape(-1, 4)
