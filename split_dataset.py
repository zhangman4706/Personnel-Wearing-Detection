import os
import shutil
import random

def split_dataset():
    # 基础路径
    base_dir = r"d:/data/mm/code/Personnel Wearing Detection/yolov12/datasets"
    
    # 原始的子目录
    sources = ["train", "valid", "test"]
    
    # 收集所有的图片与标注配对
    all_pairs = []
    
    image_exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
    
    print("[INFO] Start scanning original dataset files...")
    for src in sources:
        img_dir = os.path.join(base_dir, src, "images")
        lbl_dir = os.path.join(base_dir, src, "labels")
        
        if not os.path.exists(img_dir):
            continue
            
        for file in os.listdir(img_dir):
            name, ext = os.path.splitext(file)
            if ext in image_exts:
                img_path = os.path.join(img_dir, file)
                # 寻找对应的 txt 标签
                lbl_path = os.path.join(lbl_dir, name + ".txt")
                
                # 如果对应的 txt 不存在，记为 None
                if not os.path.exists(lbl_path):
                    lbl_path = None
                    
                all_pairs.append((img_path, lbl_path))
                
    total_count = len(all_pairs)
    print(f"[SUCCESS] Scan completed. Found {total_count} images in total.")
    if total_count == 0:
        print("[ERROR] No images found. Splitting aborted.")
        return
        
    # 打乱数据集（固定随机种子，确保划分可复现）
    random.seed(42)
    random.shuffle(all_pairs)
    
    # 计算切分点 8:1:1
    train_end = int(total_count * 0.8)
    val_end = train_end + int(total_count * 0.1)
    
    train_pairs = all_pairs[:train_end]
    val_pairs = all_pairs[train_end:val_end]
    test_pairs = all_pairs[val_end:]
    
    print(f"[INFO] Planning splits:")
    print(f"  - Train (80%): {len(train_pairs)}")
    print(f"  - Valid (10%): {len(val_pairs)}")
    print(f"  - Test (10%): {len(test_pairs)}")
    
    # 创建临时输出目录
    temp_dir = os.path.join(base_dir, "split_temp")
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
    os.makedirs(temp_dir)
    
    # 分配任务
    splits = {
        "train": train_pairs,
        "valid": val_pairs,
        "test": test_pairs
    }
    
    print("\n[INFO] Copying files to temporary directory...")
    for split_name, pairs in splits.items():
        split_img_dir = os.path.join(temp_dir, split_name, "images")
        split_lbl_dir = os.path.join(temp_dir, split_name, "labels")
        os.makedirs(split_img_dir, exist_ok=True)
        os.makedirs(split_lbl_dir, exist_ok=True)
        
        for img_path, lbl_path in pairs:
            shutil.copy2(img_path, split_img_dir)
            if lbl_path:
                shutil.copy2(lbl_path, split_lbl_dir)
                
    print("[INFO] Copy completed. Verifying data integrity...")
    
    # 数量校验
    success = True
    for split_name, pairs in splits.items():
        copied_img_count = len(os.listdir(os.path.join(temp_dir, split_name, "images")))
        expected_img_count = len(pairs)
        if copied_img_count != expected_img_count:
            print(f"[ERROR] Verification failed: expected {split_name} to have {expected_img_count} images, but got {copied_img_count}.")
            success = False
            
    if not success:
        print("[ERROR] Verification failed. Official directory will not be replaced.")
        return
        
    print("[SUCCESS] Verification passed. Replacing dataset directories...")
    
    # 备份原目录
    for src in sources:
        src_path = os.path.join(base_dir, src)
        backup_path = os.path.join(base_dir, src + "_backup")
        if os.path.exists(backup_path):
            shutil.rmtree(backup_path)
        if os.path.exists(src_path):
            os.rename(src_path, backup_path)
            
    # 将临时目录中的子目录移动为正式目录
    for src in sources:
        temp_src_path = os.path.join(temp_dir, src)
        target_path = os.path.join(base_dir, src)
        shutil.move(temp_src_path, target_path)
        
    # 清除空临时根目录
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
        
    print("\n[SUCCESS] Dataset split into 8:1:1 successfully!")
    print("Backups saved with _backup suffix (e.g. train_backup). You can delete them after verification.")

if __name__ == "__main__":
    split_dataset()
