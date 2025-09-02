import json
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

with open('Human emotion Detection/config.json') as f:
    config = json.load(f)


def build_transforms(image_size: int):
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    return train_transform, val_transform


def get_datasets():
    train_dir = 'Human emotion Detection/dataset/Emotions Dataset/Emotions Dataset/train'
    val_dir = 'Human emotion Detection/dataset/Emotions Dataset/Emotions Dataset/test'
    train_transform, val_transform = build_transforms(config["IM_SIZE"])
    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)
    return train_dataset, val_dataset


def get_dataloaders():
    train_dataset, val_dataset = get_datasets()
    batch_size = config["BATCH_SIZE"]
    # On Windows CPU-only, workers>0 can slow down or hang; pin_memory only helps with CUDA
    use_cuda = torch.cuda.is_available()
    num_workers = 0 if not use_cuda else 2
    pin_memory = use_cuda
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, train_dataset.classes


if __name__ == "__main__":
    train_loader, val_loader, classes = get_dataloaders()
    print(f"Classes: {classes}")
    images, labels = next(iter(train_loader))
    print(f"Train batch shapes: images={images.shape}, labels={labels.shape}")