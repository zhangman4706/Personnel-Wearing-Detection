from __future__ import annotations

import os
from pathlib import Path

import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "datasets"
WORK = ROOT / ".quick_train"
MODEL = ROOT / "yolov12n.pt"
EPOCHS = 10
IMAGE_SIZE = 320
TRAIN_LIMIT = 96
VAL_LIMIT = 32


def collect_images(split: str, limit: int) -> list[Path]:
    images_dir = DATASET / split / "images"
    images = sorted(
        p
        for p in images_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    if not images:
        raise FileNotFoundError(f"No images found in {images_dir}")
    return images[:limit]


def write_image_list(path: Path, images: list[Path]) -> None:
    path.write_text("\n".join(str(p) for p in images) + "\n", encoding="utf-8")


def make_quick_data_yaml(train_limit: int = TRAIN_LIMIT, val_limit: int = VAL_LIMIT) -> Path:
    WORK.mkdir(exist_ok=True)

    train_images = collect_images("train", train_limit)
    val_images = collect_images("valid", val_limit)

    train_txt = WORK / "train.txt"
    val_txt = WORK / "val.txt"
    write_image_list(train_txt, train_images)
    write_image_list(val_txt, val_images)

    source_yaml = yaml.safe_load((DATASET / "data.yaml").read_text(encoding="utf-8"))
    quick_yaml = {
        "path": str(ROOT),
        "train": str(train_txt),
        "val": str(val_txt),
        "test": str(DATASET / "test" / "images"),
        "nc": source_yaml["nc"],
        "names": source_yaml["names"],
    }

    quick_yaml_path = WORK / "quick_data.yaml"
    quick_yaml_path.write_text(yaml.safe_dump(quick_yaml, sort_keys=False), encoding="utf-8")
    return quick_yaml_path


def main() -> None:
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".yolo_config"))

    data_yaml = make_quick_data_yaml()
    print(f"Quick dataset config: {data_yaml}")
    print("Task: PPE detection classes from datasets/data.yaml")

    model = YOLO(str(MODEL))
    train_results = model.train(
        data=str(data_yaml),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=4,
        workers=0,
        device=0,
        cache=False,
        project=str(ROOT / "runs" / "detect"),
        name=f"quick_ppe_train_{EPOCHS}e",
        exist_ok=True,
        plots=False,
        verbose=True,
    )

    best_weight = Path(train_results.save_dir) / "weights" / "best.pt"
    if not best_weight.exists():
        best_weight = Path(train_results.save_dir) / "weights" / "last.pt"

    print(f"Best/last weight: {best_weight}")

    trained_model = YOLO(str(best_weight))
    metrics = trained_model.val(
        data=str(data_yaml),
        imgsz=IMAGE_SIZE,
        batch=4,
        workers=0,
        device=0,
        project=str(ROOT / "runs" / "detect"),
        name=f"quick_ppe_val_{EPOCHS}e",
        exist_ok=True,
        plots=False,
    )
    print(f"Validation mAP50-95: {metrics.box.map:.4f}")
    print(f"Validation mAP50: {metrics.box.map50:.4f}")

    test_images = collect_images("test", 40)
    test_image = test_images[0]
    best_count = -1
    for image_path in test_images:
        result = trained_model.predict(
            source=str(image_path),
            imgsz=IMAGE_SIZE,
            conf=0.01,
            device=0,
            save=False,
            verbose=False,
        )[0]
        if len(result.boxes) > best_count:
            best_count = len(result.boxes)
            test_image = image_path

    predictions = trained_model.predict(
        source=str(test_image),
        imgsz=IMAGE_SIZE,
        conf=0.01,
        device=0,
        save=True,
        project=str(ROOT / "runs" / "detect"),
        name=f"quick_ppe_predict_{EPOCHS}e",
        exist_ok=True,
    )
    print(f"Prediction source: {test_image}")
    print(f"Prediction boxes: {len(predictions[0].boxes)}")
    print(f"Prediction output: {predictions[0].save_dir}")


if __name__ == "__main__":
    main()
