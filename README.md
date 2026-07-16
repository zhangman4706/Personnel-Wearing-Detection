# CPU 电脑操作文档

本文档用于在**没有独立显卡、仅 CPU** 的 Windows 电脑上运行本项目，并调用已经训练好的模型：

```text
runs\detect\train5\weights\best.pt
```

## 1. 需要拷贝的文件

把下面整个目录拷贝到同学电脑上：

```text
D:\data\code\Personnel Wearing Detection\yolov12
```

至少要保证这些内容存在：

```text
app.py
run_app_cpu.bat
requirements.txt
ultralytics\
runs\detect\train5\weights\best.pt
datasets\
```

## 3. 安装项目依赖

使用你的虚拟环境运行以下命令：

```cmd
cd /d "你的项目路径\yolov12"
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

如果 `requirements.txt` 中个别包安装失败，优先保证下面这些包可用：

```cmd
pip install gradio==4.44.1 opencv-python PyYAML numpy
pip install huggingface-hub==0.23.2 fastapi==0.115.6 starlette==0.41.3 pydantic==2.10.6
```

## 4. 启动前端

进入项目目录：

```cmd
cd /d "你的项目路径\yolov12"
```

运行：

```cmd
run_app_cpu.bat
```

或者直接运行：

```cmd
python app.py
```

启动成功后，浏览器打开：

```text
http://127.0.0.1:7860
```

## 5. 默认调用的模型

当前前端默认使用：

```text
runs\detect\train5\weights\best.pt
```

也就是你已经训练好的工业场景人员穿戴检测模型。

## 6. 使用说明

1. 打开页面后，确认“模型权重”默认是 `runs\detect\train5\weights\best.pt`
2. 选择“图片”或“视频”
3. 上传待检测文件
4. 点击“开始检测”
5. 在右侧查看检测结果

## 7. 结果慢是正常现象

同学电脑是 CPU，没有显卡，所以：

- 图片检测可以运行
- 视频检测也可以运行，但速度会明显慢
- 首次启动和首次推理可能更慢一些

这属于正常现象，不是模型坏了。

## 8. 常见问题

### 8.1 页面打不开

确认终端里是否已经出现类似：

```text
Running on local URL:  http://127.0.0.1:7860
```

浏览器必须访问：

```text
http://127.0.0.1:7860
```

不要访问：

```text
http://0.0.0.0:7860
```

### 8.2 提示缺少模块

重新执行：

```cmd
pip install -r requirements.txt
```

如果仍报错，再补装：

```cmd
pip install gradio==4.44.1 huggingface-hub==0.23.2 fastapi==0.115.6 starlette==0.41.3 pydantic==2.10.6
```

### 8.3 推理太慢

CPU 机器本来就会慢。可以在页面中把：

- 推理尺寸从 `640` 调低到 `320`
- 先优先测试图片，不先跑长视频

## 9. 命令行直接测试模型

如果只想验证 `best.pt` 能不能用，不开前端，可以执行：

```cmd
python -c "from ultralytics import YOLO; model=YOLO(r'runs\detect\train5\weights\best.pt'); model.predict(source=r'datasets\test\images\006463_jpg.rf.02f19082420ecc5537b9d59abbe6050c.jpg', device='cpu', imgsz=320, save=True)"
```

执行完成后，会在 `runs\detect\predict*` 下生成结果图。

## 10. 给同学的最短版

如果只看最短操作：

```cmd
cd /d "你的项目路径\yolov12"
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
run_app_cpu.bat
```

然后浏览器打开：

```text
http://127.0.0.1:7860
```
