
from pathlib import Path
from collections import defaultdict
import hashlib
import csv
import random

BASE_DIR = Path(__file__).resolve().parent.parent
TRAINING_DIR = BASE_DIR / "Training"
OUTPUT_FILE = BASE_DIR / "reports" / "dataset_split.csv"

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]

SPLIT_RATIOS = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15
}

random.seed(42)

# Group identical images by SHA-256 hash.
groups = defaultdict(list)

for class_name in CLASSES:
    class_dir = TRAINING_DIR / class_name

    for image_path in class_dir.rglob("*"):
        if image_path.is_file() and image_path.suffix.lower() in {
            ".jpg", ".jpeg", ".png"
        }:
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()

            groups[(class_name, digest)].append(image_path)

# Assign each duplicate group to one split.
rows = []

for class_name in CLASSES:
    class_groups = [
        (digest, paths)
        for (label, digest), paths in groups.items()
        if label == class_name
    ]

    random.shuffle(class_groups)

    total = len(class_groups)
    train_end = int(total * SPLIT_RATIOS["train"])
    val_end = train_end + int(total * SPLIT_RATIOS["validation"])

    for index, (digest, paths) in enumerate(class_groups):
        if index < train_end:
            split = "train"
        elif index < val_end:
            split = "validation"
        else:
            split = "test"

        for path in paths:
            rows.append({
                "file_path": str(path.relative_to(BASE_DIR)),
                "class_name": class_name,
                "split": split,
                "sha256": digest
            })

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["file_path", "class_name", "split", "sha256"]
    )
    writer.writeheader()
    writer.writerows(rows)

print("\n===== NEUROTRACE DATASET SPLIT =====")

for class_name in CLASSES:
    print(f"\n{class_name.upper()}")

    for split in ["train", "validation", "test"]:
        count = sum(
            1 for row in rows
            if row["class_name"] == class_name
            and row["split"] == split
        )
        print(f"{split}: {count}")

print("\nTotal images:", len(rows))
print("Manifest saved:", OUTPUT_FILE)
print("Original Training folder was not modified.")
