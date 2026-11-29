#!/bin/bash
# 2026-11-28: 자기 학습 실험 E21c·E21·E22 (E23 YOLO11m은 7시간이라 이번엔 안 함)
cd "$(dirname "$0")"; export PYTHONIOENCODING=utf-8; PY=.venv/Scripts/python
until [ -f data/pseudo_r1/pseudo.yaml ]; do sleep 20; done
for e in E21c E21 E22; do
  $PY src/overnight.py --check --only $e >> results/overnight/check_console.txt 2>&1
  grep -a "\[점검\] 끝" results/overnight/check_console.txt | tail -1
  $PY src/overnight.py --only $e >> results/overnight/console.txt 2>&1 || echo "$e 실패"
  grep -a "$e 끝\|$e 실패" results/overnight/log.txt | tail -1
done
echo "모두 끝"
