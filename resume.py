from ultralytics import YOLO
import os

def resume_training():
    checkpoint = r"D:\data\code\Personnel Wearing Detection\yolov12\runs\detect\train4\weights\last.pt"
    if not os.path.exists(checkpoint):
        print(f"❌ 找不到断点权重文件: {checkpoint}")
        return
    
    print("\n=======================================================")
    print(f"🔄 正在从第 79 轮恢复 YOLOv12-S 模型训练")
    print(f"📁 断点权重路径: {checkpoint}")
    print("=======================================================\n")
    
    # 加载断点模型
    model = YOLO(checkpoint)
    
    # 启动断点恢复训练 (resume=True 会自动读取之前的参数，包括数据集路径、优化器等)
    model.train(resume=True)

if __name__ == "__main__":
    resume_training()
