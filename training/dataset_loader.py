"""
Dataset loader supporting UTKFace, FairFace, and IMDB-WIKI datasets.

UTKFace filename format:  [age]_[gender]_[race]_[timestamp].jpg
FairFace: CSV-based labels (age_group, gender columns)
IMDB-WIKI: MATLAB .mat files (not included in this loader, extend as needed)
"""

import os
import re
import csv
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from typing import Tuple, List



def get_train_transforms(img_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size + 20, img_size + 20)),
        transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def get_val_transforms(img_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])



class UTKFaceDataset(Dataset):
    """
    UTKFace dataset.

    Filename format: [age]_[gender]_[race]_[date&time].jpg
      gender: 0 = male, 1 = female
    """

    GENDER_MAP = {0: "male", 1: "female"}

    def __init__(self, root_dir: str, transform=None, max_age: int = 116):
        self.root_dir = root_dir
        self.transform = transform
        self.max_age = max_age
        self.samples: List[Tuple[str, int, int]] = []  # (path, age, gender)
        self._load_samples()

    def _load_samples(self):
        pattern = re.compile(r"^(\d+)_([01])_\d+_\d+\.jpg(?:\.chip\.jpg)?$")
        for fname in os.listdir(self.root_dir):
            m = pattern.match(fname)
            if m:
                age = int(m.group(1))
                gender = int(m.group(2))
                if 0 < age <= self.max_age:
                    self.samples.append((
                        os.path.join(self.root_dir, fname), age, gender
                    ))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, age, gender = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return {
            "image": image,
            "age": torch.tensor(float(age), dtype=torch.float32),
            "gender": torch.tensor(gender, dtype=torch.long),
        }



class FairFaceDataset(Dataset):
    """
    FairFace dataset.

    Expects:
      - root_dir/train/ and root_dir/val/  image folders
      - root_dir/fairface_label_train.csv  and _val.csv
    CSV columns: file, age, gender, race, service_test
    age values are strings like "0-2", "3-9", ... "70+"
    gender: "Male" or "Female"
    """

    AGE_RANGE_MIDPOINTS = {
        "0-2": 1, "3-9": 6, "10-19": 14, "20-29": 24,
        "30-39": 34, "40-49": 44, "50-59": 54, "60-69": 64, "more than 70": 75,
    }
    GENDER_MAP = {"Male": 0, "Female": 1}

    def __init__(self, root_dir: str, split: str = "train", transform=None):
        assert split in ("train", "val")
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.samples = []
        self._load_csv()

    def _load_csv(self):
        csv_path = os.path.join(self.root_dir, f"fairface_label_{self.split}.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV not found: {csv_path}")
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_path = os.path.join(self.root_dir, row["file"])
                age_str = row["age"]
                age = self.AGE_RANGE_MIDPOINTS.get(age_str, -1)
                gender = self.GENDER_MAP.get(row["gender"], -1)
                if age > 0 and gender >= 0 and os.path.exists(img_path):
                    self.samples.append((img_path, age, gender))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, age, gender = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return {
            "image": image,
            "age": torch.tensor(float(age), dtype=torch.float32),
            "gender": torch.tensor(gender, dtype=torch.long),
        }



def build_dataloaders(
    dataset_name: str,
    root_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    val_split: float = 0.15,
    img_size: int = 224,
) -> Tuple[DataLoader, DataLoader]:
    """
    Returns (train_loader, val_loader).

    dataset_name: "utkface" | "fairface"
    """
    dataset_name = dataset_name.lower()

    if dataset_name == "utkface":
        full_ds = UTKFaceDataset(root_dir, transform=get_train_transforms(img_size))
        n_val = int(len(full_ds) * val_split)
        n_train = len(full_ds) - n_val
        train_ds, val_ds = random_split(full_ds, [n_train, n_val],
                                        generator=torch.Generator().manual_seed(42))
        # Apply eval transform to val subset
        val_ds.dataset = UTKFaceDataset(root_dir,
                                        transform=get_val_transforms(img_size))
    elif dataset_name == "fairface":
        train_ds = FairFaceDataset(root_dir, "train", get_train_transforms(img_size))
        val_ds = FairFaceDataset(root_dir, "val", get_val_transforms(img_size))
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Use 'utkface' or 'fairface'.")

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=False, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=False,
    )
    return train_loader, val_loader


if __name__ == "__main__":
    print("Dataset loader module loaded successfully.")
    print("Supported: 'utkface', 'fairface'")
    print("Train transforms:", get_train_transforms())
    print("Val transforms  :", get_val_transforms())
