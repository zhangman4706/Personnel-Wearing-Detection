# Run With yolo_gpu

This project is configured to use:

```text
D:\app\anaconda3\envs\yolo_gpu\python.exe
```

The environment has CUDA enabled with Torch, and the project uses a local `.yolo_config` directory so Ultralytics does not need to write to the Windows roaming profile.

## Quick GPU Check

```cmd
cd /d "D:\data\code\Personnel Wearing Detection\yolov12"
predict_sample_gpu.bat
```

Expected output includes `device NVIDIA GeForce RTX 4060 Laptop GPU` during startup or a GPU inference line, and the result image is saved under:

```text
runs\detect\sample_gpu
```

## Start Web Demo

```cmd
cd /d "D:\data\code\Personnel Wearing Detection\yolov12"
run_app_gpu.bat
```

Open:

```text
http://127.0.0.1:7860
```

The app defaults to the local `yolov12n.pt` weight to avoid downloading missing model files.

## Train On Included PPE Dataset

```cmd
cd /d "D:\data\code\Personnel Wearing Detection\yolov12"
train_real_gpu.bat
```

The dataset config is:

```text
datasets\data.yaml
```

Current classes:

```text
Hardhat, Mask, NO-Hardhat, NO-Mask, NO-Safety Vest, Person, Safety Cone, Safety Vest, machinery, vehicle
```

Training outputs are written under:

```text
runs\detect\train*
```

## Fast Closed Loop

For a quick industrial PPE detection smoke test, run:

```cmd
cd /d "D:\data\code\Personnel Wearing Detection\yolov12"
quick_train_gpu.bat
```

This uses a small subset of the included dataset, trains YOLOv12n for 10 epochs on GPU, validates it, and writes a visible prediction result under:

```text
runs\detect\quick_ppe_predict_10e
```
