@echo off
setlocal
cd /d "%~dp0"
set "YOLO_CONFIG_DIR=%~dp0.yolo_config"
set "PYTHON=D:\app\anaconda3\envs\yolo_gpu\python.exe"

if not exist "%PYTHON%" (
    echo Cannot find yolo_gpu python: %PYTHON%
    exit /b 1
)

"%PYTHON%" -c "from ultralytics import YOLO; model=YOLO('yolov12n.pt'); r=model.predict(source=r'datasets\train\images\-1670-_png_jpg.rf.0123125bb5159f8434130dcf436fd887.jpg', device=0, imgsz=640, conf=0.25, save=True, project='runs/detect', name='sample_gpu', exist_ok=True); print('boxes:', len(r[0].boxes)); print('saved:', r[0].save_dir)"
endlocal
