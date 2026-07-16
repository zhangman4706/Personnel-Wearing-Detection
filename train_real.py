import os
from ultralytics import YOLO

def train_real_dataset():
    # ==========================
    # 1. 核心配置区域 (请您根据实际解压情况核对路径)
    # ==========================
    # 假设您将下载出来的完整 Roboflow 压缩包内容解压到了 yolov12/datasets 文件夹内
    # 也就是保证 d:\data\code\Personnel Wearing Detection\yolov12\datasets\data.yaml 存在
    dataset_yaml = os.path.abspath("datasets/data.yaml")
    
    print("\n=======================================================")
    print("🚀 正在启动真实工业穿戴数据集 (Comprehensive PPE) 训练")
    print(f"📁 目标数据集配置文件: {dataset_yaml}")
    print("=======================================================\n")
    
    if not os.path.exists(dataset_yaml):
        print(f"❌ 找不到 {dataset_yaml}，请确保您已经把从 Roboflow 载的 zip 解压并放置到了正确层级。")
        return

    # ==========================
    # 2. 载入模型 (使用 YOLOv12-N 极速版预训练模型)
    # ==========================
    model = YOLO("yolov12n.pt")
    
    # ==========================
    # 3. 启动 GPU 训练
    # ==========================
    results = model.train(
        data=dataset_yaml, 
        epochs=300,         # 设定 300 轮训练
        patience=50,        # 早停增大为 50 轮，留足收敛空间
        imgsz=640,          # 640 分辨率
        device="0",         # 绑定当前主力 GPU
        batch=8,            # 设定合理的 batch_size
        optimizer="auto",   # 回归自动选择以匹配 SGD 优化器
        cos_lr=True,        # 开启余弦学习率策略
        label_smoothing=0.0,# 关闭标签平滑，释放在小数据集上的最大召回潜力
        close_mosaic=10,    # 在最后 10 轮关闭 Mosaic 增强以稳定模型收敛
        cache=False,        # 关闭缓存防止内存溢出
        workers=0,          # 关闭 Windows 多进程加载，彻底解决内存抖动报错
        plots=True,         # 自动保存图表
        amp=True            # 启用 AMP 混合精度训练，Nano 在 AMP 下收敛极其稳定且速度提升一倍
    )
    
    print("\n🎉 真实数据集训练完成！")
    print("您的最终模型权重保存在 runs/detect/train/weights/best.pt 取出来即可用于日常布署。")

if __name__ == "__main__":
    train_real_dataset()
