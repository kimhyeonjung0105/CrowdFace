"""
UMN 패닉 영상(Crowd-Activity-All.avi, 장면 11개 이어 붙임)을 장면별 클립으로 자르고 바닥 설정(대략)을 붙임 → data/umn/clips/
  - 장면 경계 = 정답 빨간 글자('Abnormal Crowd Activity')가 끝나는 프레임 (eval_umn.labels)
  - 모든 장면은 평소 12~26초 → 이상 0.7~7초. crowd_alarm.py의 이상행동 감시(처음 10초 = 평소)가 그대로 맞음
  - 빨간 정답 글자는 그대로 둠 → 영상에서 '정답 이상 구간'과 우리 경보를 같이 볼 수 있음
  - 바닥 크기는 원근 정보가 없어 사람 키로 어림한 값(±30% 이상). 이상행동은 평소 대비 z점수라 크기 오차에 거의 안 흔들림
    (단 ㎡당 밀도는 의미 없음 — 이 영상은 사람 10~20명이라 밀도 경보 대상이 아님)
사용법: python src/umn_clips.py   →  python src/crowd_alarm.py data/umn/clips/UMN_01_잔디밭.mp4 out.mp4 --foot 3
"""
import sys, json, pathlib
import numpy as np, cv2

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import eval_umn as U

OUT = ROOT / "data/umn/clips"
# 장소별 바닥 네 점(320×240 화면, 왼쪽 위·오른쪽 위·오른쪽 아래·왼쪽 아래)과 실제 크기(m, 가로·세로) — 사람 키 약 1.7m로 어림
FLOORS = {"잔디밭": ([[10, 0], [310, 0], [320, 240], [0, 240]], [16, 13]),
          "실내 복도": ([[100, 70], [170, 70], [205, 240], [20, 240]], [5, 20]),
          "광장": ([[0, 0], [320, 0], [320, 240], [0, 240]], [15, 11])}


def main():
    f = ROOT / "results/umn/labels.npy"
    lab = np.load(f) if f.exists() else U.labels()
    d = np.diff(np.r_[0, lab, 0]); ends = np.nonzero(d == -1)[0]
    starts = np.r_[0, ends[:-1]]; ends[-1] = len(lab)
    OUT.mkdir(parents=True, exist_ok=True); frames = list(U.frames()); info = []
    for k, (a, b) in enumerate(zip(starts, ends), 1):
        place = next(nm for s, e, nm in U.SCENES if s <= a < e)
        p = OUT / f"UMN_{k:02d}_{place}.mp4"
        vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
        for i in range(a, b):
            vw.write(frames[i][1])
        vw.release()
        q, size = FLOORS[place]
        p.with_name(p.name + ".floor.json").write_text(json.dumps({"floor": q, "size": size}, ensure_ascii=False), encoding="utf-8")
        on = np.nonzero(lab[a:b])[0]
        info.append({"클립": p.name, "장소": place, "길이 초": round((b - a) / 30, 1), "정답 이상 시작 초": round(on[0] / 30, 1), "정답 이상 끝 초": round((on[-1] + 1) / 30, 1)})
        print(info[-1])
    (OUT / "clips.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
