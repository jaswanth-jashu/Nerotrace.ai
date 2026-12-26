
import sys
from pathlib import Path
import torch

# Add the main project directory to Python's import path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from ai_engine.preprocessing.mri_dataset import MRIDataset

CSV_PATH = BASE_DIR / "reports" / "dataset_split.csv"

train_dataset = MRIDataset(CSV_PATH, "train")
validation_dataset = MRIDataset(CSV_PATH, "validation")
test_dataset = MRIDataset(CSV_PATH, "test")

print("\n===== NEUROTRACE MRI DATASET TEST =====")

print("Training images:", len(train_dataset))
print("Validation images:", len(validation_dataset))
print("Testing images:", len(test_dataset))

image, label = train_dataset[0]

print("\nSample image shape:", image.shape)
print("Sample label:", label.item())
print("Image data type:", image.dtype)
print("Image tensor ready:", isinstance(image, torch.Tensor))

print("\nDATASET PIPELINE TEST COMPLETED")
