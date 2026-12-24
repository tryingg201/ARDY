
import pandas as pd
from pathlib import Path
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms


class PlantDiseaseDataset(Dataset):
    def __init__(self, csv_file, image_root, model_name, augment=False):
        self.data = pd.read_csv(csv_file)
        self.image_root = Path(image_root)
        self.model_name = model_name

        if model_name not in ("mobilenet_v2", "efficientnet_b0"):
            raise ValueError(f"Unsupported model: {model_name}")

        if self.data["path"].isna().any():
            raise ValueError("Manifest contains missing image paths.")

        if self.data["class_idx"].nunique() != 23:
            raise ValueError("Expected exactly 23 classes in manifest.")

        transform_list = [
            transforms.Resize(
                (224, 224),
                interpolation=transforms.InterpolationMode.BILINEAR
            )
        ]

        if augment:
            transform_list.extend([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(
                    15,
                    interpolation=transforms.InterpolationMode.BILINEAR
                ),
                transforms.ColorJitter(
                    brightness=0.15,
                    contrast=0.15
                )
            ])

        transform_list.append(transforms.ToTensor())
        self.transform = transforms.Compose(transform_list)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        image_path = self.image_root / row["path"]

        with Image.open(image_path) as img:
            image = img.convert("RGB")
            image = self.transform(image)

        if self.model_name == "mobilenet_v2":
            image = image * 2.0 - 1.0
        else:
            image = transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)
            )(image)

        label = int(row["class_idx"])

        return image, label
