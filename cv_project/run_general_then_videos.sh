#!/bin/bash
# 2026-11-28: head_general 3차 학습(JHU 좌표 고친 데이터) → 높은 카메라 영상을 head_general로 다시 만들기
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python
$PY src/overnight.py --only E20 >> results/overnight/console.txt 2>&1 || echo "E20 실패"
CONF=$($PY -c "
import json; r=json.load(open('results/overnight/summary.json',encoding='utf-8'))['E20']['result']; r=r[0] if isinstance(r,list) else r
print(r['other_ch']['head_general']['used']['conf'])")
echo "head_general conf=$CONF"
for v in HT21-03 HT21-13 HT21-12 HT21-14 MOT20-02 MOT20-03 MOT20-05 MOT20-08; do
  $PY src/video_bench.py render --only $v --model head_general --conf $CONF 2>&1 | grep -a "영상 \|Error"
done
echo "모두 끝"
