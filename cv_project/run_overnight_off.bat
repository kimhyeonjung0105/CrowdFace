@echo off
chcp 65001 >nul
title CrowdFace 밤샘 실험 - 끝나면 PC 종료 (이 창을 닫으면 멈춤)
cd /d "C:\Users\User\Desktop\컴퓨터비전_미니프로젝트\CrowdHuman\cv_project"
if not exist results\overnight mkdir results\overnight
echo 실험 진행 기록: results\overnight\log.txt
.venv\Scripts\python.exe src\overnight.py --shutdown >> results\overnight\console.txt 2>&1
