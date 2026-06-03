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
    # 2. 载入模型 (使用之前下好的最新 YOLOv12-N 轻量版预训练模型)
    # ==========================
    model = YOLO("yolov12n.pt")
    
    # ==========================
    # 3. 启动 GPU 训练
    # ==========================
    # 实战训练通常需要跑个几百轮（比如100），为了不至于太久，您可以随时在命令行按 Ctrl+C 中断，它会自动保存目前的最佳权重。
    results = model.train(
        data=dataset_yaml, 
        epochs=100,         # 工业实战建议至少 100~300 个 epoch 以达到最佳召回率
        imgsz=640,          # 针对安全帽、手套等小目标，640 或 800 分辨率较好
        device="0",         # 绑定当前主力 GPU
        batch=8,            # 降低 Batch 以防爆显存
        cache=False,        # 您的内存已满，关闭缓存以防系统崩溃
        workers=0,          # 【核心修复】：关闭 Windows 多进程加载，彻底解决 [WinError 1455] 页面文件太小报错！
        plots=True          # 自动保存精准度曲线、混淆矩阵等好看的可视化评估图
    )
    
    print("\n🎉 真实数据集训练完成！")
    print("您的最终模型权重保存在 runs/detect/train/weights/best.pt 取出来即可用于日常布署。")

if __name__ == "__main__":
    train_real_dataset()
