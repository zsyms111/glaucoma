@echo off
chcp 65001 >nul
if "%~1"==":open" goto open
cd /d "%~dp0"
set "PYTHONNOUSERSITE=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONPATH="
set "PYTHONHOME="
if not defined APP_PORT set "APP_PORT=5010"
set "PY=%~dp0python\python.exe"
if not exist "%PY%" set "PY=python"
echo 正在启动青光眼筛查智能体，首次加载模型约需 10-30 秒，就绪后自动打开浏览器 http://127.0.0.1:%APP_PORT%
echo 使用期间请不要关闭本窗口。
start "" /b cmd /c ""%~f0" :open"
"%PY%" app\server.py
pause
exit /b

:open
rem 等服务就绪再打开浏览器（没有 curl 的老系统就固定等 15 秒）；延时用 ping，timeout 在无控制台输入时会直接报错
where curl >nul 2>nul || (ping -n 16 127.0.0.1 >nul & goto ready)
for /l %%i in (1,1,90) do (
  curl -s -o nul http://127.0.0.1:%APP_PORT%/ && goto ready
  ping -n 2 127.0.0.1 >nul
)
:ready
start "" http://127.0.0.1:%APP_PORT%
exit /b
