@echo off
echo ==============================================
echo Starting YOLOv12 GPU Environment Setup: yolo_gpu
echo ==============================================

echo [1/4] Creating conda virtual environment (python=3.10)...
call conda create -n yolo_gpu python=3.10 -y

echo [2/4] Activating virtual environment...
call conda activate yolo_gpu

echo [3/4] Installing PyTorch GPU version (CUDA 11.8)...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

echo [4/4] Installing YOLOv12 requirements.txt...
cd /d "%~dp0"
pip install -r requirements.txt

echo ==============================================
echo Setup Complete!
echo Please use: conda activate yolo_gpu
echo ==============================================
pause
