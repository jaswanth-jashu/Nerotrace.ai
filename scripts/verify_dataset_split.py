
from pathlib import Path
from collections import defaultdict, Counter
import csv

BASE_DIR = Path(__file__).resolve().parent.parent
MANIFEST = BASE_DIR / "reports" / "dataset_split.csv"

hash_splits = defaultdict(set)
split_counts = Counter()
class_counts = Counter()
missing_files = []

with MANIFEST.open("r", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        image_path = BASE_DIR / row["file_path"]
        digest = row["sha256"]
        split = row["split"]
        class_name = row["class_name"]

        split_counts[split] += 1
        class_counts[(class_name, split)] += 1
        hash_splits[digest].add(split)

        if not image_path.is_file():
            missing_files.append(row["file_path"])

leaked_hashes = {
    digest: splits
    for digest, splits in hash_splits.items()
    if len(splits) > 1
}

print("\n===== DATASET SPLIT VERIFICATION =====")
print("Total manifest rows:", sum(split_counts.values()))
print("Training images:", split_counts["train"])
print("Validation images:", split_counts["validation"])
print("Testing images:", split_counts["test"])
print("Missing image files:", len(missing_files))
print("Hashes appearing across multiple splits:", len(leaked_hashes))

print("\n===== CLASS DISTRIBUTION =====")

for class_name in ["glioma", "meningioma", "notumor", "pituitary"]:
    print(f"\n{class_name.upper()}")
    for split in ["train", "validation", "test"]:
        print(f"{split}: {class_counts[(class_name, split)]}")

if missing_files:
    print("\nMissing file examples:", missing_files[:5])

if leaked_hashes:
    print("\nDuplicate leakage detected!")
else:
    print("\nNo exact duplicate hashes cross split boundaries.")

if not missing_files and not leaked_hashes:
    print("\nBASIC VERIFICATION PASSED")
else:
    print("\nVERIFICATION NEEDS ATTENTION")
