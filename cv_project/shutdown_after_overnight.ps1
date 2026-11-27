# 밤샘 실험(overnight.py)이 끝나면 5분 뒤 컴퓨터를 끈다.
# 취소: 이 창을 닫거나, 종료 알림이 뜬 뒤 5분 안에  cmd에서  shutdown /a
param([int]$ProcId = 20300)
$Host.UI.RawUI.WindowTitle = "CrowdFace 실험 끝나면 PC 종료 (취소하려면 이 창 닫기)"
Write-Host "실험 프로그램(PID $ProcId)이 끝나기를 기다리는 중..."
try { Wait-Process -Id $ProcId -ErrorAction Stop } catch { Write-Host "이미 끝나 있음" }
$log = Join-Path $PSScriptRoot "results\overnight\log.txt"
Add-Content -Encoding utf8 $log ("[{0}] 실험 프로그램 종료 확인 → 5분 뒤 PC 종료 예약" -f (Get-Date -Format "MM-dd HH:mm:ss"))
shutdown /s /t 300 /c "CrowdFace 밤샘 실험이 끝나 5분 뒤 컴퓨터를 끕니다. 취소: cmd에서 shutdown /a"
