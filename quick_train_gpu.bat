@echo off
setlocal
cd /d "%~dp0"
set "YOLO_CONFIG_DIR=%~dp0.yolo_config"
set "PYTHON=D:\app\anaconda3\envs\yolo_gpu\python.exe"

if not exist "%PYTHON%" (
    echo Cannot find yolo_gpu python: %PYTHON%
    exit /b 1
)

"%PYTHON%" quick_train_closed_loop.py
endlocal
