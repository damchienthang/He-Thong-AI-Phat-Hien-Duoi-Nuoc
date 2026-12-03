@echo off
title Giam sat an toan ho boi - Nhom 7
echo.
echo  =============================================================
echo    HE THONG GIAM SAT AN TOAN HO BOI (RF-DETR + BoT-SORT)
echo  =============================================================
echo.

echo  Dang kiem tra va giai phong cong 8000 neu co phien cu...
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8000 -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }"

cd /d "%~dp0app\backend"
echo  Dang nap mo hinh RF-DETR Large + BoT-SORT + Safety Net (khoang 20-30s)...
echo  Trinh duyet se tu dong mo ngay khi Server san sang tai http://localhost:8000
start /b powershell -NoProfile -Command "for($i=0;$i -lt 90;$i++){ try { $r=Invoke-WebRequest -Uri 'http://127.0.0.1:8000/api/status' -UseBasicParsing -TimeoutSec 1 -ErrorAction Stop; if($r.StatusCode -eq 200){ Start-Process 'http://localhost:8000'; break } } catch {}; Start-Sleep -Seconds 2 }"

if exist "C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe" (
    "C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe" -m uvicorn main:app --host 0.0.0.0 --port 8000
) else (
    python -m uvicorn main:app --host 0.0.0.0 --port 8000
)
pause
