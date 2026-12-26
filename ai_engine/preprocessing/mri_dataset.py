
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class MRIDataset(Dataset):

    def __init__(self, csv_path, split):
        self.base_dir = Path(__file__).resolve().parents[2]

        manifest = pd.read_csv(csv_path)

        self.data = manifest[
            manifest["split"] == split
        ].reset_index(drop=True)

        self.classes = [
            "glioma",
            "meningioma",
            "notumor",
            "pituitary"
        ]

        self.class_to_idx = {
            name: index
            for index, name in enumerate(self.classes)
        }

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = self.base_dir / row["file_path"]

        image = Image.open(image_path).convert("RGB")

        image = self.transform(image)

        label = self.class_to_idx[row["class_name"]]

        return image, torch.tensor(label, dtype=torch.long)
