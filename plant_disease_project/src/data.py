import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from .config import IMAGENET_MEAN, IMAGENET_STD, NUM_WORKERS

IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.bmp'}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def discover_images(root):
    root = Path(root)
    classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    rows = []
    for label, class_name in enumerate(classes):
        for f in sorted((root / class_name).iterdir()):
            if f.suffix.lower() in IMAGE_EXT:
                rows.append({'path': str(f), 'class_name': class_name, 'label': label})
    return pd.DataFrame(rows)


def stratified_split(df, seed=42, val_size=0.15, test_size=0.15):
    train_val, test = train_test_split(df, test_size=test_size, stratify=df['label'], random_state=seed)
    relative_val = val_size / (1.0 - test_size)
    train, val = train_test_split(train_val, test_size=relative_val, stratify=train_val['label'], random_state=seed)
    out = pd.concat([
        train.assign(split='train'),
        val.assign(split='val'),
        test.assign(split='test'),
    ]).reset_index(drop=True)
    return out


def class_names_from_metadata(metadata):
    return metadata.sort_values('label').drop_duplicates('label')['class_name'].tolist()


def make_transforms(augmentation=False, image_size=224):
    normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    eval_tf = T.Compose([T.Resize((image_size, image_size)), T.ToTensor(), normalize])
    if augmentation:
        train_tf = T.Compose([
            T.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(20),
            T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.03),
            T.ToTensor(),
            normalize,
        ])
    else:
        train_tf = eval_tf
    return train_tf, eval_tf


class LeafDataset(Dataset):
    def __init__(self, df, transform):
        self.paths = df['path'].tolist()
        self.labels = df['label'].astype(int).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = Image.open(self.paths[index]).convert('RGB')
        return self.transform(image), self.labels[index]


def _worker_init(worker_id):
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)


def make_dataloaders(metadata, batch_size=32, augmentation=False, image_size=224, num_workers=NUM_WORKERS, seed=42):
    train_tf, eval_tf = make_transforms(augmentation, image_size)
    loaders = {}
    pin = torch.cuda.is_available()
    for split in ['train', 'val', 'test']:
        part = metadata[metadata['split'] == split].reset_index(drop=True)
        dataset = LeafDataset(part, train_tf if split == 'train' else eval_tf)
        generator = torch.Generator()
        generator.manual_seed(seed)
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == 'train'),
            drop_last=False,
            num_workers=num_workers,
            pin_memory=pin,
            persistent_workers=num_workers > 0,
            worker_init_fn=_worker_init,
            generator=generator,
        )
    return loaders


def compute_class_weights(metadata):
    part = metadata[metadata['split'] == 'train'] if 'split' in metadata.columns else metadata
    num_classes = int(metadata['label'].max()) + 1
    counts = part['label'].value_counts().reindex(range(num_classes)).fillna(1).values.astype(np.float64)
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def denormalize(tensor):
    mean = torch.tensor(IMAGENET_MEAN, device=tensor.device).view(-1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=tensor.device).view(-1, 1, 1)
    return (tensor * std + mean).clamp(0, 1)


def split_crop_disease(class_name):
    parts = class_name.split('___')
    crop = parts[0].replace('_', ' ').replace(',', '')
    disease = parts[1].replace('_', ' ') if len(parts) > 1 else 'unknown'
    return crop, disease
