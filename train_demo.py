import os
import urllib.request
import yaml
from ultralytics import YOLO

def setup_demo_dataset():
    """创建一个极其微小的“安全帽”测试数据集，用于CPU模式下的代码跑通测试"""
    base_dir = os.path.abspath("demo_ppe_dataset")
    images_dir = os.path.join(base_dir, "images", "train")
    labels_dir = os.path.join(base_dir, "labels", "train")
    
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)
    
    # 模拟下载一张图片作为测试 (这里下载一张开源的示例占位图，由于网络原因有时可能需要多试几次)
    img_path = os.path.join(images_dir, "test_img1.jpg")
    if not os.path.exists(img_path):
        print("正在下载测试图片...")
        urllib.request.urlretrieve("https://ultralytics.com/images/zidane.jpg", img_path)
    
    # 写入一个代表 “安全帽” (假定类别为0) 的伪YOLO标签格式 
    # 格式: class x_center y_center width height
    label_path = os.path.join(labels_dir, "test_img1.txt")
    with open(label_path, "w") as f:
        f.write("0 0.5 0.5 0.2 0.2\n")  # 人造边界框

    # 构建并生成 YOLO 的 Dataset YAML 配置文件
    yaml_path = os.path.abspath("demo_ppe.yaml")
    dataset_cfg = {
        "path": base_dir,
        "train": "images/train",
        "val": "images/train", # 因为只是demo测试，验证集和训练集用同一个
        "nc": 2,               # 类别数量
        "names": {0: "Helmet", 1: "Vest"} # 我们定义的两个类别
    }
    
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(dataset_cfg, f, allow_unicode=True)
        
    print(f"微型测试数据集构建完成！配置文件路径: {yaml_path}")
    return yaml_path

def start_training():
    yaml_path = setup_demo_dataset()
    
    print("\n==================================")
    print("开始调用 YOLOv12 预训练模型 (yolov12n.pt)")
    print("并在独立显卡(GPU)上运行训练体验 (见证 GPU 的加速计算能力)")
    print("==================================\n")
    
    # 1. 初始化模型
    model = YOLO("yolov12n.pt")
    
    # 2. 启动训练模型（显卡跑： device='0'） 
    # 既然有了显卡，我们恢复 640 正常像素规模，进行 5 个 epochs 的高帧率训练！
    results = model.train(
        data=yaml_path, 
        epochs=5,       # 在显卡上可以轻松多训几轮
        imgsz=640,      # YOLO 默认正常分辨率
        device="0",     # 0 代表您的第一张 NVIDIA 显卡
        plots=True      # 可视化结果保存
    )
    
    print("\n🎉 训练测试已经完成！")
    print("您可以前往 yolov12/runs/detect/train 目录下查看您的“训练成果”图片和日志了！")

if __name__ == "__main__":
    start_training()
