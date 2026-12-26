
from pathlib import Path
from collections import defaultdict
import hashlib

BASE = Path(__file__).resolve().parent.parent
TRAINING = BASE / "Training"

hash_map = defaultdict(list)

for class_dir in TRAINING.iterdir():
    if not class_dir.is_dir():
        continue

    for image_path in class_dir.rglob("*"):
        if image_path.is_file() and image_path.suffix.lower() in [".jpg", ".jpeg"]:
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            hash_map[digest].append({
                "class": class_dir.name,
                "file": image_path.name
            })

duplicate_groups = [items for items in hash_map.values() if len(items) > 1]

same_class = 0
cross_class = 0

print("\n===== DUPLICATE IMAGE REPORT =====")

for group in duplicate_groups:
    classes = {item["class"] for item in group}

    if len(classes) > 1:
        cross_class += 1
        print("\nCROSS-CLASS DUPLICATE:")
        for item in group:
            print(item["class"], "->", item["file"])
    else:
        same_class += 1

print("\n===== SUMMARY =====")
print("Total duplicate groups:", len(duplicate_groups))
print("Same-class duplicate groups:", same_class)
print("Cross-class duplicate groups:", cross_class)
print("Original images have NOT been modified.")
