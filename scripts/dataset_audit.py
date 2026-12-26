
from pathlib import Path
from PIL import Image
from collections import Counter
import hashlib

BASE_DIR = Path(__file__).resolve().parent.parent
TRAINING_DIR = BASE_DIR / "Training"

classes = ["glioma", "meningioma", "notumor", "pituitary"]
extensions = {".jpg", ".jpeg", ".png"}

total_valid = 0
total_corrupted = 0
dimensions = Counter()
hashes = set()

print("\n===== NEUROTRACE DATASET AUDIT =====")

for class_name in classes:
    folder = TRAINING_DIR / class_name
    valid = 0
    corrupted = 0

    for path in folder.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue

        try:
            with Image.open(path) as img:
                img.verify()

            with Image.open(path) as img:
                dimensions[img.size] += 1

            hashes.add(hashlib.sha256(path.read_bytes()).hexdigest())
            valid += 1

        except Exception:
            corrupted += 1

    total_valid += valid
    total_corrupted += corrupted

    print(f"\n{class_name.upper()}")
    print(f"Valid images: {valid}")
    print(f"Corrupted images: {corrupted}")

print("\n===== FINAL RESULTS =====")
print(f"Total valid images: {total_valid}")
print(f"Total corrupted images: {total_corrupted}")
print(f"Unique image hashes: {len(hashes)}")
print(f"Image dimensions found: {dict(dimensions)}")
